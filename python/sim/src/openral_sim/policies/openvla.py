r"""OpenVLA / OpenVLA-OFT policy adapter.

Wraps the `OpenVLA <https://openvla.github.io>`_ family — a Prismatic VLM
(DINOv2 + SigLIP fused vision backbone + Llama-2 7B) with a discrete action
head — and its OFT fine-tuning recipe (arXiv:2502.19645). The first in-tree
checkpoint is ``RLinf/RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood``: an
OpenVLA-OFT bridge policy RL-tuned (PPO) on ManiSkill3
``PutOnPlateInScene25``, run here on the SimplerEnv WidowX put-on-plate
tasks it actually solves (``unnorm_key=bridge_orig``) since the bridge_orig
norm stats are WidowX-specific and don't transfer to the Panda embodiment.

Like MolmoAct2 (and unlike the lerobot adapters), OpenVLA is **not** a lerobot
policy. It ships as a transformers *custom-code* model (``trust_remote_code``,
``auto_map`` → ``OpenVLAForActionPrediction``) and is driven through its own
``predict_action`` API rather than lerobot's ``select_action`` queue:

- The eval-layer ``Observation`` (a flat ``state`` +
  ``images`` dict) is turned into a single 224×224 RGB + the prompt
  ``In: What action should the robot take to {instruction.lower()}?\nOut: `` and
  passed to ``predict_action(**inputs, unnorm_key=...)``. The RLinf checkpoint
  uses no proprio (``use_proprio=False``). RLinf-family checkpoints may instead
  request ``generate_action_verl`` via ``policy_extras`` to mirror their PPO eval
  path (right-padded prompt, temperature sampling).
- ``predict_action`` decodes the 256-bin discrete action tokens and
  de-normalizes them with the checkpoint's embedded ``unnorm_key`` stats
  (``bridge_orig``: 6 EE deltas rescaled, gripper passed through). For
  checkpoints whose custom code returns *normalized* tokens instead, set
  ``vla.extra['openvla_actions_prenormalized']=True`` and the adapter applies
  ``_unnormalize_action`` itself.
- The returned chunk (OFT: 8 × 7-D; base OpenVLA: a single 7-D action) is
  replayed one step at a time and re-inferred when the queue empties — the same
  closed-loop replay MolmoAct2 / the lerobot adapters get.

NF4 quantization reuses the adapter-agnostic helpers in
``openral_sim._quantization``; the 7.5 B bf16 backbone is ~16 GB and OOMs an
8 GB consumer GPU, so int4 (~7 GB, matching bf16 accuracy per the OpenVLA paper
Table 2) brings it into reach. The CUDA expandable-segments allocator
(``default_expandable_segments``) keeps the inference peak placeable on a
tight 8 GB card, mirroring the MolmoAct2 recipe.

This module imports torch / transformers lazily so installing ``openral-sim``
never pulls them transitively.
"""

from __future__ import annotations

import contextlib
import enum
import importlib.util
import os
import sys
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core.exceptions import ROSConfigError
from openral_rskill._diagnostics import phase_timer
from openral_rskill._vla_core import (
    build_chunk_executor,
    manifest_camera_slots,
    release_torch_modules,
    resolve_camera_keys,
    resolve_device,
    resolve_image_preprocessing,
    resolve_n_action_steps,
    resolve_rskill_repo_id,
)
from openral_rskill.quantization_gate import pro_quantization

from openral_sim._quantization import (
    finish_check,
    require_supported_dtype,
    resolve_quant_plan,
)
from openral_sim._sidecar_common import default_expandable_segments
from openral_sim.policies._policy_loading import is_commit_sha, load_manifest_for_spec
from openral_sim.registry import POLICIES

if TYPE_CHECKING:
    from openral_core import VLASpec

    from openral_sim.rollout import Observation

_log = structlog.get_logger(__name__)

# OpenVLA prompt template (openvla README / modeling code). The instruction is
# lowercased; the model was trained on this exact wrapper.
_PROMPT_TEMPLATE = "In: What action should the robot take to {instr}?\nOut: "

# RLinf OpenVLA-OFT default de-normalization key (config.json ``norm_stats``).
_DEFAULT_UNNORM_KEY = "bridge_orig"

# predict_action emits either a single (action_dim,) action (base OpenVLA) or a
# (chunk, action_dim) chunk (OFT). 7-D bridge action: 3 EE pos Δ + 3 rot Δ + 1
# gripper.
_DEFAULT_ACTION_DIM = 7
_DEFAULT_GENERATION_METHOD = "predict_action"
_GENERATE_ACTION_VERL = "generate_action_verl"
_ACTION_CHUNK_NDIM = 2

_ALLOW_REMOTE_CODE_ENV = "OPENRAL_ALLOW_REMOTE_CODE"


# ── Pure helpers (unit-tested in tests/unit/sim/test_openvla_adapter.py) ─────


def _decode_prompt(instruction: str) -> str:
    """Wrap a task instruction in the OpenVLA prompt template (lowercased)."""
    return _PROMPT_TEMPLATE.format(instr=instruction.strip().lower())


def _unnormalize_action(norm: NDArray[np.float32], stats: dict[str, Any]) -> NDArray[np.float32]:
    """Un-normalize an OpenVLA action in ``[-1, 1]`` with embedded q01/q99 stats.

    Implements OpenVLA's ``BOUNDS_Q99`` de-normalization, per masked dim::

        action = 0.5 * (norm + 1) * (q99 - q01) + q01

    Dims whose ``mask`` is ``False`` (the gripper) are passed through unchanged.
    Only needed when a checkpoint's custom ``predict_action`` returns *normalized*
    tokens; the stock OpenVLA code already un-normalizes internally.

    Args:
        norm: Normalized action in ``[-1, 1]`` of length ``action_dim``.
        stats: The checkpoint's ``norm_stats[unnorm_key]`` dict with an
            ``"action"`` entry carrying ``q01`` / ``q99`` / ``mask`` lists.

    Returns:
        1-D ``float32`` un-normalized action of length ``action_dim``.
    """
    action_stats = stats["action"]
    q01 = np.asarray(action_stats["q01"], dtype=np.float32)
    q99 = np.asarray(action_stats["q99"], dtype=np.float32)
    mask = np.asarray(action_stats["mask"], dtype=bool)
    norm = np.asarray(norm, dtype=np.float32)
    scaled = 0.5 * (norm + 1.0) * (q99 - q01) + q01
    return np.where(mask, scaled, norm).astype(np.float32)


def _as_action_chunk(arr: Any, action_dim: int) -> NDArray[np.float32]:
    """Normalize an OpenVLA action return value to ``(chunk, action_dim)``."""
    if action_dim <= 0:
        raise ROSConfigError(f"openvla_action_dim must be > 0, got {action_dim!r}.")
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim == 0:
        raise ROSConfigError("OpenVLA returned a scalar action; expected a vector or chunk.")
    if out.ndim == 1 and out.shape[0] > action_dim and out.shape[0] % action_dim == 0:
        out = out.reshape(-1, action_dim)
    elif out.ndim == 1:
        out = out[None, :]
    elif out.ndim > _ACTION_CHUNK_NDIM:
        out = out.reshape(-1, out.shape[-1])
    if out.shape[-1] > action_dim:
        out = out[:, :action_dim]
    if out.shape[-1] != action_dim:
        raise ROSConfigError(
            f"OpenVLA returned action chunk with last dimension {out.shape[-1]}, "
            f"expected openvla_action_dim={action_dim}."
        )
    return np.ascontiguousarray(out, dtype=np.float32)


def _postprocess_action_chunk(
    arr: NDArray[np.float32],
    *,
    action_scale: float,
    binarize_gripper: bool,
    gripper_threshold: float,
    invert_gripper: bool = False,
) -> NDArray[np.float32]:
    """Apply explicit env-side action transforms from ``policy_extras``."""
    out = np.asarray(arr, dtype=np.float32).copy()
    if action_scale != 1.0:
        out[:, : min(6, out.shape[1])] *= np.float32(action_scale)
    if binarize_gripper and out.shape[1] >= _DEFAULT_ACTION_DIM:
        out[:, 6] = np.where(out[:, 6] > gripper_threshold, 1.0, -1.0).astype(np.float32)
    if invert_gripper and out.shape[1] >= _DEFAULT_ACTION_DIM:
        # OpenVLA emits +1 = open; LIBERO's env takes +1 = close.
        out[:, 6] = -out[:, 6]
    return np.ascontiguousarray(out, dtype=np.float32)


def _extra_bool(extra: dict[str, object], key: str, default: bool) -> bool:
    value = extra.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    raise ROSConfigError(f"OpenVLA policy_extras.{key} must be a bool, got {value!r}.")


def _extra_float(extra: dict[str, object], key: str, default: float) -> float:
    value = extra.get(key, default)
    try:
        out = float(str(value))
    except (TypeError, ValueError) as exc:
        raise ROSConfigError(
            f"OpenVLA policy_extras.{key} must be a finite float, got {value!r}."
        ) from exc
    if not np.isfinite(out):
        raise ROSConfigError(f"OpenVLA policy_extras.{key} must be a finite float, got {value!r}.")
    return out


def _extra_int_or_none(extra: dict[str, object], key: str) -> int | None:
    value = extra.get(key)
    if value is None:
        return None
    try:
        out = int(str(value))
    except (TypeError, ValueError) as exc:
        raise ROSConfigError(
            f"OpenVLA policy_extras.{key} must be an integer, got {value!r}."
        ) from exc
    if out < 0:
        raise ROSConfigError(f"OpenVLA policy_extras.{key} must be >= 0, got {out!r}.")
    return out


def _extra_positive_int_or_none(extra: dict[str, object], key: str) -> int | None:
    out = _extra_int_or_none(extra, key)
    if out == 0:
        raise ROSConfigError(f"OpenVLA policy_extras.{key} must be > 0, got 0.")
    return out


# ── Load-phase helpers (per-adapter, mirroring pi05 / molmoact2 convention) ──


def _openvla_phase(name: str, **fields: Any) -> Any:
    """``phase_timer`` shortcut for OpenVLA load phases (GPU footprint on)."""
    return phase_timer(name, prefix="openvla", gpu_mb=True, log=_log, **fields)


def _import_transformers() -> tuple[Any, Any]:
    """Import the OpenVLA auto-model + ``AutoProcessor``.

    OpenVLA is a transformers custom-code model (``auto_map`` →
    ``OpenVLAForActionPrediction``), loaded with ``trust_remote_code=True``. It is
    NOT a lerobot policy. An NF4 load takes its ``quantization_config`` from
    OpenRAL Pro (ADR-0123).

    OpenVLA's ``auto_map`` keys the model on ``AutoModelForVision2Seq``, which
    Transformers 5 removed. Every load goes through a compatibility loader that
    reads the repo's legacy auto map and loads the referenced dynamic class
    directly, so the ``prismatic`` shim and the timm patches apply on either
    Transformers major.

    Returns ``(auto_model_cls, AutoProcessor)``, untyped
    (transformers has no strict stubs in this workspace).

    Raises:
        ROSConfigError: If transformers / torch are not installed.
    """
    try:
        import transformers
        from transformers import AutoProcessor
    except ImportError as exc:  # pragma: no cover - opt-in dependency
        from openral_sim.policy_deps import model_family_install_hint

        raise ROSConfigError(
            "OpenVLA adapter requires transformers (custom-code model loaded via "
            "AutoModelForVision2Seq + trust_remote_code). "
            f"{model_family_install_hint('openvla')} (underlying: {exc!r})"
        ) from exc
    _install_tokenization_compat(transformers)
    return _AutoModelForVision2SeqCompat, AutoProcessor


class _AutoModelForVision2SeqCompat:
    """Compatibility loader for OpenVLA repos keyed to legacy AutoModelForVision2Seq."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, *args: Any, **kwargs: Any) -> Any:
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        config = kwargs.get("config")
        revision = kwargs.get("revision")
        trust_remote_code = bool(kwargs.get("trust_remote_code"))
        if config is None:
            config = AutoConfig.from_pretrained(
                pretrained_model_name_or_path,
                trust_remote_code=trust_remote_code,
                revision=revision,
            )
            kwargs["config"] = config
        auto_map = getattr(config, "auto_map", None)
        class_ref = auto_map.get("AutoModelForVision2Seq") if isinstance(auto_map, dict) else None
        if not isinstance(class_ref, str):
            raise ROSConfigError(
                "OpenVLA checkpoint requires AutoModelForVision2Seq, but Transformers "
                "does not expose that class and config.auto_map has no "
                "AutoModelForVision2Seq entry."
            )
        _install_prismatic_oft_compat()
        # Any: the class is repo-shipped remote code resolved at runtime;
        # there is no static type to check against.
        model_cls: Any = get_class_from_dynamic_module(
            class_ref,
            pretrained_model_name_or_path,
            revision=revision,
        )
        _install_legacy_openvla_model_compat(model_cls)
        with _legacy_openvla_timm_version_guard():
            model = model_cls.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        _unpack_timm1_featurizer_lists(model)
        return model


def _unpack_timm1_featurizer_lists(model: Any) -> None:
    """Make the vision featurizers return a tensor under timm 1.x.

    The remote code sets ``featurizer.forward = unpack_tuple(get_intermediate_layers)``,
    which unpacks only a ``tuple``; timm 1.x returns a ``list``, so the forward
    pass hands ``torch.cat`` a list.
    """
    backbone = getattr(model, "vision_backbone", None)
    for name in ("featurizer", "fused_featurizer"):
        featurizer: Any = getattr(backbone, name, None)
        forward = getattr(featurizer, "forward", None)
        if forward is None:
            continue

        def _first_of_list(*args: Any, __forward: Any = forward, **kwargs: Any) -> Any:
            result = __forward(*args, **kwargs)
            return result[0] if isinstance(result, list) else result

        featurizer.forward = _first_of_list


def _install_legacy_openvla_model_compat(model_cls: type[Any]) -> None:
    """Patch legacy OpenVLA remote classes for newer Transformers init hooks."""
    cls: Any  # Any: monkey-patching attributes onto dynamically-loaded remote classes
    for cls in model_cls.__mro__:
        # Only the repo's remote-code classes: patching a Transformers base class here
        # would change every model in the process.
        if not str(cls.__module__).startswith("transformers_modules"):
            continue
        # The remote ``_init_weights`` re-randomizes every Linear / Conv2d. Transformers 5
        # runs it after loading on modules it does not mark as loaded, which wiped the
        # timm patch-embedding convs of both vision backbones (the policy went blind).
        # The remote code itself says it is for inference / fine-tuning only. Transformers 5
        # also computes the RoPE ``inv_freq`` buffers (non-persistent, not in the checkpoint)
        # only in the base ``_init_weights``; skipping it left them as uninitialized memory.
        if "_init_weights" in cls.__dict__ and not getattr(
            cls.__dict__["_init_weights"], "_openral_compat", False
        ):

            def _init_rotary_only(self: Any, module: Any) -> None:
                if "RotaryEmbedding" in type(module).__name__:
                    from transformers import PreTrainedModel

                    PreTrainedModel._init_weights(self, module)  # type: ignore[no-untyped-call,unused-ignore]  # reason: untyped in some transformers installs

            _init_rotary_only._openral_compat = True  # type: ignore[attr-defined]
            cls._init_weights = _init_rotary_only
        tie_weights = cls.__dict__.get("tie_weights")
        if tie_weights is None or getattr(tie_weights, "_openral_compat", False):
            continue

        def _tie_weights_compat(
            self: Any,
            *args: Any,
            __tie_weights: Any = tie_weights,
            **kwargs: Any,
        ) -> Any:
            return __tie_weights(self)

        _tie_weights_compat._openral_compat = True  # type: ignore[attr-defined]
        cls.tie_weights = _tie_weights_compat


@contextlib.contextmanager
def _legacy_openvla_timm_version_guard() -> Any:
    """Let legacy OpenVLA remote code pass its strict pre-1.0 timm version check."""
    try:
        # reason: timm is optional — lerobot 0.6.0 moved it behind the `timm-dep`
        # extra; the surrounding try/except ImportError already handles its absence.
        import timm  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        yield
        return

    original_version = getattr(timm, "__version__", None)
    if isinstance(original_version, str) and original_version.split(".", 1)[0] == "1":
        timm.__version__ = "0.9.16"
        _log.warning(
            "openvla_legacy_timm_version_guard_enabled",
            original_version=original_version,
            reported_version=timm.__version__,
        )
        try:
            yield
        finally:
            timm.__version__ = original_version
        return
    yield


class _OpenVLANormalizationType(str, enum.Enum):
    NORMAL = "normal"
    BOUNDS = "bounds"
    BOUNDS_Q99 = "bounds_q99"


def _install_prismatic_oft_compat() -> None:
    """Install minimal OpenVLA-OFT ``prismatic`` symbols when the package is absent."""
    # A shim from an earlier load has ``__spec__ = None``, on which find_spec raises.
    if "prismatic" in sys.modules or importlib.util.find_spec("prismatic") is not None:
        return
    import torch

    # Any: these are synthetic module shims whose attributes are the legacy
    # `prismatic` package surface the remote OpenVLA code imports — set
    # dynamically by design.
    constants_mod: Any = ModuleType("prismatic.vla.constants")
    constants_mod.IGNORE_INDEX = -100
    constants_mod.ACTION_TOKEN_BEGIN_IDX = 31743
    constants_mod.STOP_INDEX = 2
    constants_mod.NUM_ACTIONS_CHUNK = 8
    constants_mod.ACTION_DIM = 7
    constants_mod.ACTION_PROPRIO_NORMALIZATION_TYPE = _OpenVLANormalizationType.BOUNDS_Q99
    constants_mod.NormalizationType = _OpenVLANormalizationType

    train_utils_mod: Any = ModuleType("prismatic.training.train_utils")

    def get_current_action_mask(token_ids: Any) -> Any:
        newline_positions = token_ids != constants_mod.IGNORE_INDEX
        cumsum = torch.cumsum(newline_positions, dim=1)
        mask = (cumsum >= 1) & (cumsum <= constants_mod.ACTION_DIM)
        return (token_ids > constants_mod.ACTION_TOKEN_BEGIN_IDX) * mask

    def get_next_actions_mask(token_ids: Any) -> Any:
        newline_positions = token_ids != constants_mod.IGNORE_INDEX
        cumsum = torch.cumsum(newline_positions, dim=1)
        mask = cumsum > constants_mod.ACTION_DIM
        return (token_ids > constants_mod.ACTION_TOKEN_BEGIN_IDX) * mask

    train_utils_mod.get_current_action_mask = get_current_action_mask
    train_utils_mod.get_next_actions_mask = get_next_actions_mask

    prismatic_mod: Any = ModuleType("prismatic")
    prismatic_mod.__path__ = []
    training_mod: Any = ModuleType("prismatic.training")
    training_mod.__path__ = []
    vla_mod: Any = ModuleType("prismatic.vla")
    vla_mod.__path__ = []
    training_mod.train_utils = train_utils_mod
    vla_mod.constants = constants_mod
    prismatic_mod.training = training_mod
    prismatic_mod.vla = vla_mod

    sys.modules.setdefault("prismatic", prismatic_mod)
    sys.modules.setdefault("prismatic.training", training_mod)
    sys.modules.setdefault("prismatic.training.train_utils", train_utils_mod)
    sys.modules.setdefault("prismatic.vla", vla_mod)
    sys.modules.setdefault("prismatic.vla.constants", constants_mod)


def _install_tokenization_compat(transformers: Any) -> None:
    """Restore tokenization symbols older OpenVLA remote code imports.

    Some pinned OpenVLA/OFT repositories import ``PaddingStrategy`` and related
    type aliases from ``transformers.tokenization_utils``. Newer Transformers
    exposes them from ``tokenization_utils_base`` instead. Installing the aliases
    before ``trust_remote_code`` import keeps the pinned remote code working
    without editing or vendoring third-party model files.
    """
    import importlib
    import sys

    tokenization_utils_modules: list[Any] = []
    for module in (
        getattr(transformers, "tokenization_utils", None),
        sys.modules.get("transformers.tokenization_utils"),
    ):
        if module is not None and all(module is not seen for seen in tokenization_utils_modules):
            tokenization_utils_modules.append(module)
    with contextlib.suppress(ImportError):
        module = importlib.import_module("transformers.tokenization_utils")
        if all(module is not seen for seen in tokenization_utils_modules):
            tokenization_utils_modules.append(module)

    tokenization_base = getattr(transformers, "tokenization_utils_base", None)
    if tokenization_base is None:
        tokenization_base = sys.modules.get("transformers.tokenization_utils_base")
    if tokenization_base is None:
        with contextlib.suppress(ImportError):
            tokenization_base = importlib.import_module("transformers.tokenization_utils_base")
    if not tokenization_utils_modules or tokenization_base is None:
        return
    for name in ("PaddingStrategy", "PreTokenizedInput", "TextInput", "TruncationStrategy"):
        if not hasattr(tokenization_base, name):
            continue
        value = getattr(tokenization_base, name)
        for tokenization_utils in tokenization_utils_modules:
            if not hasattr(tokenization_utils, name):
                setattr(tokenization_utils, name, value)


def _strip_hf_uri(uri: str | None, *, field_name: str) -> tuple[str, str | None]:
    """Strip ``hf://`` and split a trailing ``@revision``.

    Args:
        uri: A manifest URI like ``hf://owner/repo`` or ``hf://owner/repo@sha``.
        field_name: The manifest field name, for the error message.

    Returns:
        ``(repo_id, revision_or_None)``.

    Raises:
        ROSConfigError: If the URI is missing / not an ``hf://`` repo.
    """
    value = (uri or "").strip()
    if not value.startswith("hf://"):
        raise ROSConfigError(
            f"OpenVLA adapter needs the rSkill manifest's {field_name} to be an "
            f"hf:// repo (e.g. 'hf://RLinf/RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood'), "
            f"got {value!r}."
        )
    repo_id, _, revision = value[len("hf://") :].partition("@")
    return repo_id, (revision or None)


def _require_remote_code_ack(source_repo: str, revision: str | None) -> None:
    """Require an immutable revision and explicit remote-code acknowledgement.

    OpenVLA's ``from_pretrained`` executes ``modeling_prismatic.py`` shipped in
    the repo. The repo id is manifest/operator-supplied and rSkill signature
    verification is not yet implemented, so this is a remote-code
    execution sink. Require ``OPENRAL_ALLOW_REMOTE_CODE=1``, mirroring the
    MolmoAct2 gate and ``OPENRAL_ALLOW_UNSAFE_PICKLE``.

    Raises:
        ROSConfigError: If the revision is unpinned or acknowledgement is absent.
    """
    if not is_commit_sha(revision):
        raise ROSConfigError(
            f"OpenVLA executes checkpoint-supplied code from {source_repo!r}; "
            "the rSkill weights_uri must pin an immutable '@<40-hex commit sha>' "
            f"revision, got {revision!r}."
        )
    if os.environ.get(_ALLOW_REMOTE_CODE_ENV, "0") != "1":
        raise ROSConfigError(
            f"OpenVLA loads custom code from '{source_repo}' via "
            "trust_remote_code=True, which executes arbitrary Python from the repo "
            "(remote-code-execution risk for untrusted or unverified weights). rSkill "
            "signature verification is not yet implemented, so this is "
            f"blocked by default. To load a TRUSTED repo, set: export {_ALLOW_REMOTE_CODE_ENV}=1 "
            "(the manifest must also pin an immutable revision SHA)."
        )


def _resolve_unnorm_key(spec: VLASpec, model: Any) -> str:
    """Resolve the de-normalization key: vla.extra → model.config → default.

    OpenVLA checkpoints embed multiple Open-X norm-stat tables in ``config.json``;
    ``unnorm_key`` selects the right one. The RLinf checkpoint ships
    ``norm_stats`` keyed ``bridge_orig``.
    """
    extra = getattr(spec, "extra", {}) or {}
    if extra.get("openvla_unnorm_key"):
        return str(extra["openvla_unnorm_key"])
    cfg_key = getattr(getattr(model, "config", None), "unnorm_key", None)
    if isinstance(cfg_key, str) and cfg_key:
        return cfg_key
    norm_stats = getattr(getattr(model, "config", None), "norm_stats", None)
    if isinstance(norm_stats, dict) and len(norm_stats) == 1:
        return str(next(iter(norm_stats)))
    return _DEFAULT_UNNORM_KEY


# ── Adapter ──────────────────────────────────────────────────────────────────


@dataclass
class _OpenVLAAdapter:
    """OpenVLA / OpenVLA-OFT adapter — drives ``predict_action`` with chunk replay."""

    spec: VLASpec
    device: str
    _model: Any
    _processor: Any
    _torch: Any
    _unnorm_key: str = _DEFAULT_UNNORM_KEY
    _action_dim: int = _DEFAULT_ACTION_DIM
    _camera_keys: tuple[str, ...] = field(default_factory=lambda: ("camera1",))
    # LIBERO renders upside down; OpenVLA's LIBERO checkpoints train on the 180°-rotated view.
    _flip_images_180: bool = False
    # Stock OpenVLA un-normalizes inside predict_action; set True for forks that
    # return normalized tokens (then the adapter applies _unnormalize_action).
    _actions_prenormalized: bool = False
    _autocast_dtype: Any = None
    _generation_method: str = _DEFAULT_GENERATION_METHOD
    _do_sample: bool = False
    _temperature: float = 0.6
    _padding_max_length: int | None = None
    _action_scale: float = 1.0
    _binarize_gripper: bool = False
    _invert_gripper: bool = False
    _gripper_threshold: float = 0.5
    _torch_seed: int | None = None
    _last_input_frame: NDArray[np.uint8] | None = None
    _chunk_executor: Any = None

    def last_input_frame(self) -> NDArray[np.uint8] | None:
        return self._last_input_frame

    def reset(self) -> None:
        if self._chunk_executor is not None:
            self._chunk_executor.reset()
        _seed_torch_for_sampling(self._torch, self._torch_seed)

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

    def _collect_image(self, observation: Observation) -> Any:
        """Return the single RGB frame OpenVLA consumes, as a PIL Image."""
        from PIL import Image

        raw = observation.get("images", {})
        for cam_key in self._camera_keys:
            img = raw.get(cam_key)
            if img is not None:
                frame = np.asarray(img)
                if self._flip_images_180:
                    frame = frame[::-1, ::-1]
                frame = np.ascontiguousarray(frame, dtype=np.uint8)
                self._last_input_frame = frame
                return Image.fromarray(frame)
        raise ROSConfigError(
            "OpenVLA adapter got no camera frames; expected an observation image "
            f"for one of {self._camera_keys!r}, saw {list(raw)!r}."
        )

    def _predict_chunk(
        self, observation: Observation, instruction: str
    ) -> list[NDArray[np.float32]]:
        """Run ``predict_action`` once and return the replayable action chunk."""
        torch = self._torch
        image = self._collect_image(observation)
        task = instruction or observation.get("task", "")
        prompt = _decode_prompt(task)

        if self._generation_method == _GENERATE_ACTION_VERL:
            proc_kwargs: dict[str, Any] = {"text": [prompt], "images": [image]}
            if self._padding_max_length is not None:
                proc_kwargs.update(
                    {"padding": "max_length", "max_length": self._padding_max_length}
                )
            inputs = self._processor(**proc_kwargs)
        else:
            inputs = self._processor(prompt, image)
        inputs = inputs.to(self.device, dtype=self._autocast_dtype or torch.bfloat16)

        device_type = self.device.split(":", 1)[0]
        if self._autocast_dtype is not None and device_type in {"cuda", "cpu"}:
            autocast_ctx: Any = torch.amp.autocast(
                device_type=device_type, dtype=self._autocast_dtype
            )
        else:
            autocast_ctx = contextlib.nullcontext()

        with torch.no_grad(), autocast_ctx:
            if self._generation_method == _GENERATE_ACTION_VERL:
                if not hasattr(self._model, _GENERATE_ACTION_VERL):
                    raise ROSConfigError(
                        "OpenVLA policy_extras.openvla_generation_method="
                        f"{_GENERATE_ACTION_VERL!r} was requested, but the loaded model "
                        "does not expose generate_action_verl()."
                    )
                padding_idx = getattr(
                    getattr(self._processor, "tokenizer", None), "pad_token_id", None
                )
                if padding_idx is None:
                    padding_idx = getattr(
                        getattr(self._processor, "tokenizer", None), "eos_token_id", 2
                    )
                out = self._model.generate_action_verl(
                    **inputs,
                    unnorm_key=self._unnorm_key,
                    do_sample=self._do_sample,
                    temperature=self._temperature,
                    padding_idx=padding_idx,
                )
            else:
                out = self._model.predict_action(
                    **inputs, unnorm_key=self._unnorm_key, do_sample=self._do_sample
                )

        # OpenVLA-OFT ``predict_action`` returns a ``(actions, hidden_states)``
        # tuple; the action half is the (already un-normalized) chunk, flattened
        # to ``(num_chunk * action_dim,)`` (verified live 2026-06-19: 8*7=56).
        act = out[0] if isinstance(out, (tuple, list)) else out
        if hasattr(act, "detach"):
            act = act.detach().to(torch.float32).cpu().numpy()
        arr = _as_action_chunk(act, self._action_dim)
        # Fallback de-norm only for checkpoints whose custom code returns
        # *normalized* tokens (the stock OpenVLA path already un-normalizes).
        if self._actions_prenormalized:
            stats = self._model.config.norm_stats[self._unnorm_key]
            arr = np.stack([_unnormalize_action(row, stats) for row in arr])
        arr = _postprocess_action_chunk(
            arr,
            action_scale=self._action_scale,
            binarize_gripper=self._binarize_gripper,
            invert_gripper=self._invert_gripper,
            gripper_threshold=self._gripper_threshold,
        )
        return [np.ascontiguousarray(row, dtype=np.float32) for row in arr]


def _load_openvla_model(
    *,
    torch: Any,
    auto_model_cls: Any,
    auto_processor_cls: Any,
    repo_id: str,
    revision: str | None,
    device: str,
    dtype_str: str | None,
) -> tuple[Any, Any]:
    """Load the OpenVLA model + processor, NF4-quantized when requested."""
    use_nf4 = dtype_str == "nf4"
    common = {"trust_remote_code": True, "revision": revision}

    with _openvla_phase("processor"):
        processor = auto_processor_cls.from_pretrained(repo_id, **common)

    load_kwargs: dict[str, Any] = {
        **common,
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "attn_implementation": "eager",
    }
    if use_nf4:
        pro = pro_quantization(what="openvla")
        load_kwargs["quantization_config"] = pro.hf_quantization_config("nf4", torch)
        # A 4-bit model is placed at load time; it cannot be .to()-moved after.
        # Use the integer CUDA index ({"": 0}) — accelerate's single-device
        # dispatch path is sensitive to the device_map form for quantized
        # custom-code models (verified live 2026-06-19 with accelerate 0.33).
        cuda_index = int(device.split(":", 1)[1]) if ":" in device else 0
        load_kwargs["device_map"] = {"": cuda_index}

    with _openvla_phase("from_pretrained", nf4=use_nf4):
        model = auto_model_cls.from_pretrained(repo_id, **load_kwargs)

    if not use_nf4:
        with _openvla_phase("to_device", device=device):
            model = model.to(device)
    model.eval()
    _patch_unnormalize_for_accelerate(model)
    return model, processor


def _patch_unnormalize_for_accelerate(model: Any) -> None:
    """Make OpenVLA's ``_unnormalize_actions`` tolerate a CUDA predicted tensor.

    OpenVLA's custom ``_unnormalize_actions`` runs ``np.where(...)`` directly on
    the predicted-action tensor, which assumes it is on CPU. Under accelerate's
    device-map hooks (used for the 4-bit load) the tensor stays on CUDA, so the
    implicit ``np.asarray`` raises "can't convert cuda tensor to numpy". Wrap the
    bound method to move the tensor to CPU first (verified live 2026-06-19). A
    no-op for checkpoints without this method.
    """
    orig = getattr(model, "_unnormalize_actions", None)
    if orig is None:
        return

    def _cpu_first(normalized_actions: Any, unnorm_key: Any = None) -> Any:
        if hasattr(normalized_actions, "detach"):
            normalized_actions = normalized_actions.detach().cpu().numpy()
        return orig(normalized_actions, unnorm_key)

    model._unnormalize_actions = _cpu_first


def _seed_torch_for_sampling(torch: Any, seed: int | None) -> None:
    """Pin torch sampling for stochastic OpenVLA generation when requested."""
    if seed is None:
        return
    torch.manual_seed(seed)
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@POLICIES.register(
    "openvla",
    install_groups=("vla",),
    # timm: the trust_remote_code prismatic backbone imports it at load.
    required_imports=("transformers", "timm"),
)
def _build_openvla(env_cfg: Any) -> _OpenVLAAdapter:
    """Load an OpenVLA / OpenVLA-OFT checkpoint as a transformers custom-code model."""
    spec = env_cfg.vla
    device = resolve_device(spec)

    if device.startswith("cuda"):
        default_expandable_segments()

    with _openvla_phase("imports"):
        import torch

        auto_model_cls, auto_processor_cls = _import_transformers()

    # The rSkill manifest is the source of truth for the repo id + dtype.
    resolve_rskill_repo_id(spec.weights_uri, adapter_name="OpenVLA")  # validates the reference
    manifest = load_manifest_for_spec(spec)
    if manifest is None:
        raise ROSConfigError(
            "OpenVLA adapter requires a bare rSkill reference as weights_uri "
            f"resolving to a manifest; got {spec.weights_uri!r}."
        )
    repo_id, revision = _strip_hf_uri(manifest.weights_uri, field_name="weights_uri")
    _require_remote_code_ack(repo_id, revision)

    # The load is bf16 (optionally NF4-packed via bitsandbytes on CUDA); there
    # is no int8 / fp16 / fp32 path, and NF4 needs CUDA.
    plan = resolve_quant_plan(
        spec,
        manifest,
        default="nf4" if device.startswith("cuda") else "bf16",
        checkpoint=manifest.weights_uri,
    )
    require_supported_dtype(plan, frozenset({"nf4", "bf16", "none"}), "openvla")
    dtype_str = plan.dtype
    if dtype_str == "nf4" and not device.startswith("cuda"):
        raise ROSConfigError(
            f"nf4 quantization for OpenVLA requires a CUDA device; got device={device!r}. "
            "Set OPENRAL_QUANTIZATION_DTYPE=bf16 to load on CPU."
        )
    repo_id, revision = finish_check(plan, repo_id, revision, what="OpenVLA")
    model, processor = _load_openvla_model(
        torch=torch,
        auto_model_cls=auto_model_cls,
        auto_processor_cls=auto_processor_cls,
        repo_id=repo_id,
        revision=revision,
        device=device,
        dtype_str=dtype_str,
    )
    extra = getattr(spec, "extra", {}) or {}
    torch_seed = _extra_int_or_none(extra, "openvla_torch_seed")
    _seed_torch_for_sampling(torch, torch_seed)

    scene_cameras = getattr(env_cfg.scene, "cameras", None)
    # OpenVLA's processor takes one image positionally (no checkpoint key to
    # rename); the default is the slot(s) the manifest declares.
    cam_keys = resolve_camera_keys(
        manifest,
        spec.extra,
        scene_cameras=scene_cameras,
        default=manifest_camera_slots(manifest),
    )

    action_dim = int(extra.get("openvla_action_dim", _DEFAULT_ACTION_DIM))
    generation_method = str(extra.get("openvla_generation_method", _DEFAULT_GENERATION_METHOD))
    if generation_method not in {_DEFAULT_GENERATION_METHOD, _GENERATE_ACTION_VERL}:
        raise ROSConfigError(
            "OpenVLA policy_extras.openvla_generation_method must be "
            f"{_DEFAULT_GENERATION_METHOD!r} or {_GENERATE_ACTION_VERL!r}, got "
            f"{generation_method!r}."
        )

    adapter = _OpenVLAAdapter(
        spec=spec,
        device=device,
        _model=model,
        _processor=processor,
        _torch=torch,
        _unnorm_key=_resolve_unnorm_key(spec, model),
        _action_dim=action_dim,
        _camera_keys=cam_keys,
        _flip_images_180=resolve_image_preprocessing(manifest, spec.extra).flip_180,
        _actions_prenormalized=bool(extra.get("openvla_actions_prenormalized", False)),
        _autocast_dtype=torch.bfloat16 if device.startswith("cuda") else None,
        _generation_method=generation_method,
        _do_sample=_extra_bool(extra, "openvla_do_sample", False),
        _temperature=_extra_float(extra, "openvla_temperature", 0.6),
        _padding_max_length=_extra_positive_int_or_none(extra, "openvla_padding_max_length"),
        _action_scale=_extra_float(extra, "openvla_action_scale", 1.0),
        _binarize_gripper=_extra_bool(extra, "openvla_binarize_gripper", False),
        _invert_gripper=_extra_bool(extra, "openvla_invert_gripper", False),
        _gripper_threshold=_extra_float(extra, "openvla_gripper_threshold", 0.5),
        _torch_seed=torch_seed,
    )
    adapter._chunk_executor = build_chunk_executor(
        spec.extra,
        chunk_fn=adapter._chunk_forward,
        chunk_size=resolve_n_action_steps(manifest, dict(spec.extra or {}), default=1),
        adapter_name="openvla",
    )
    return adapter
