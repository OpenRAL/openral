"""Sub-16-bit weights need OpenRAL Pro (ADR-0123).

Open OpenRAL loads and runs weights in ``fp32``, ``fp16`` and ``bf16``. Every
format of 8 bits or fewer (``int8``, ``fp8``, ``int4`` / NF4, ``fp4_nvfp4``) needs
the OpenRAL Pro quantization package, which registers the ``quantization``
module in the ``openral.pro_modules`` entry-point group. This covers quantizing at
load time, loading an OpenRAL-made pre-quantized pack, and loading a checkpoint
quantized upstream. A label never decides alone: the types a file stores are read from it
(:mod:`openral_rskill.weight_types`).

Four checks, one rule. Each raises ``ROSConfigError`` naming the dtype, the
caller and OpenRAL Pro, and never falls back to a wider dtype: a skill's recorded
benchmarks describe its declared dtype (CLAUDE.md §1.4).

- :func:`require_pro_for_dtype`: a resolved dtype token (the policy adapters,
  through ``openral_sim._quantization.resolve_quant_plan``).
- :func:`runtime_dtype_for_manifest`: an rSkill manifest's runtime dtype (its
  ``pro_default`` variant under Pro), when a reward monitor, the scene VLM, the manifest
  detector or segmenter is built. :func:`require_pro_for_manifest` adds its checkpoints.
- :func:`require_pro_for_checkpoint`: a checkpoint's own ``config.json`` and the headers of
  the safetensors files a load opens (:mod:`openral_rskill.weight_files`), where the weights
  are opened and on the source that is opened. It returns the commit it checked, which is
  the one to load.
- :func:`require_pro_for_onnx`: an ONNX model's stored weights.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, NamedTuple

import structlog
from openral_core import QuantizationDtype
from openral_core.exceptions import ROSConfigError

from openral_rskill.backend_registry import load_pro_module
from openral_rskill.weight_files import (
    _ADAPTER_FILE,
    Loader,
    checkpoint_weight_files,
    local_weight_files,
)
from openral_rskill.weight_types import (
    low_bit_onnx_weights,
    low_bit_safetensors_weights,
    read_safetensors_entries,
)

if TYPE_CHECKING:
    from openral_core import RSkillManifest

log = structlog.get_logger(__name__)

#: Logical name of the Pro module, in the ``openral.pro_modules`` group.
PRO_QUANTIZATION_MODULE = "quantization"

#: Every spelling of a format of 8 bits or fewer that a manifest, a scene, the
#: ``OPENRAL_QUANTIZATION_DTYPE`` override or a sidecar flag may carry.
SUB_16_BIT_DTYPES: frozenset[str] = frozenset(
    {"int8", "fp8", "int4", "nf4", "4bit", "8bit", "fp4", "nvfp4", "fp4_nvfp4"}
)


def is_sub_16_bit(dtype: object) -> bool:
    """Whether ``dtype`` (a token or a ``QuantizationDtype``) is 8 bits or fewer.

    Example:
        >>> is_sub_16_bit("int4"), is_sub_16_bit("bf16"), is_sub_16_bit(None)
        (True, False, False)
    """
    if dtype is None:
        return False
    return str(getattr(dtype, "value", dtype)).strip().lower() in SUB_16_BIT_DTYPES


def pro_quantization_installed() -> bool:
    """Whether the OpenRAL Pro quantization module is installed and loads.

    A module that is installed but fails to import counts as absent (logged at error
    level by ``load_pro_module``), so 16/32-bit models keep running and every
    sub-16-bit load below stays refused, with the import error in the message.

    Example:
        >>> isinstance(pro_quantization_installed(), bool)
        True
    """
    return load_pro_module(PRO_QUANTIZATION_MODULE)[0] is not None


def _pro_status() -> str:
    """``""``, or a sentence saying the Pro module is there but does not load."""
    module, reason = load_pro_module(PRO_QUANTIZATION_MODULE)
    broken = module is None and reason != "not installed"
    return f" The OpenRAL Pro quantization package is {reason}." if broken else ""


def _pro_refusal(token: str, *, what: str) -> ROSConfigError:
    return ROSConfigError(
        f"{what} requests {token!r} weights. Formats of 8 bits or fewer (int8, fp8, "
        "int4/NF4, nvfp4) need the OpenRAL Pro quantization package (ADR-0123); open "
        "OpenRAL runs fp32, fp16 and bf16. Install OpenRAL Pro, or run a 16/32-bit "
        "variant of this model." + _pro_status()
    )


def require_pro_for_dtype(dtype: object, *, what: str) -> None:
    """Refuse a sub-16-bit ``dtype`` unless OpenRAL Pro's quantization is installed.

    Args:
        dtype: The requested dtype token (``"nf4"``, ``"int8"``, ``"bf16"`` …) or a
            ``QuantizationDtype``. ``None`` and 16/32-bit dtypes always pass.
        what: Names the load for the error (the rSkill or the policy family).

    Raises:
        ROSConfigError: ``dtype`` is 8 bits or fewer and the Pro module is absent
            or does not load.

    Example:
        >>> require_pro_for_dtype("bf16", what="smolvla")  # open dtype: passes
    """
    if not is_sub_16_bit(dtype):
        return
    if pro_quantization_installed():
        log.info("quantization.pro_provider", dtype=str(getattr(dtype, "value", dtype)), what=what)
        return
    raise _pro_refusal(str(getattr(dtype, "value", dtype)), what=what)


def pro_quantization(*, what: str) -> ModuleType:
    """The OpenRAL Pro quantization module, which carries every sub-16-bit loader.

    Open adapters call its NF4 / LLM.int8 rewrites and pre-quantized pack loaders
    through this (ADR-0123 step 3); open ships no bitsandbytes code of its own.

    Args:
        what: Names the load for the error (the rSkill or the policy family).

    Raises:
        ROSConfigError: the Pro module is absent or does not load.
    """
    mod, _ = load_pro_module(PRO_QUANTIZATION_MODULE)
    if mod is None:
        raise _pro_refusal("sub-16-bit", what=what)
    return mod


#: Sidecar ``--quantization`` tokens of 8 bits or fewer.
_SIDECAR_SUB_16_BIT = frozenset({"nf4", "int8", "prequantized_nf4"})


def sidecar_quantization_args(dtype: str | None, *, what: str, rewrites: bool = False) -> list[str]:
    """The ``--quantization-config`` argv a sidecar takes for a sub-16-bit load.

    A sidecar runs in its own venv, where OpenRAL Pro is not installed, so the
    adapter asks Pro for the ``BitsAndBytesConfig`` keyword arguments here and
    passes them as JSON; the sidecar only calls ``BitsAndBytesConfig(**kwargs)``
    and refuses any sub-16-bit load without them (ADR-0123 step 3), so a
    sidecar runs only fp16 / bf16 / fp32 unless OpenRAL Pro is installed.

    Args:
        dtype: The sidecar's ``--quantization`` token (``"nf4"``, ``"int8"``,
            ``"prequantized_nf4"``, ``"none"`` …). 16/32-bit tokens get no config.
        what: Names the load for the error.
        rewrites: Also pass ``--pro-quant-module``, the path of Pro's sidecar
            Linear-rewrite file, for a sidecar that rewrites its own modules
            (LingBot, BEHAVIOR GR00T) rather than handing the config to
            ``from_pretrained``.

    Returns:
        ``["--quantization-config", "<json>"]`` (plus ``["--pro-quant-module",
        "<path>"]`` with ``rewrites``), or ``[]``.

    Raises:
        ROSConfigError: ``dtype`` is sub-16-bit and Pro is absent.

    Example:
        >>> sidecar_quantization_args("none", what="xr1")
        []
    """
    if dtype not in _SIDECAR_SUB_16_BIT:
        return []
    pro = pro_quantization(what=what)
    kwargs = pro.hf_quantization_kwargs("int8" if dtype == "int8" else "nf4")
    args = ["--quantization-config", json.dumps(kwargs, sort_keys=True)]
    if rewrites:
        args += ["--pro-quant-module", pro.sidecar_module_path()]
    return args


#: ``--quantization`` token of the bf16 / NF4 transformers loaders (the Qwen VLM and
#: LocateAnything sidecars, the in-process Robometer scorer), per dtype they load.
_HF_SIDECAR_TOKENS = {"bf16": "none", "int4": "nf4"}


def sidecar_token_for_dtype(dtype: QuantizationDtype, *, what: str) -> str:
    """The ``--quantization`` token a bf16 / NF4 sidecar takes for ``dtype``.

    ``bf16`` -> ``none`` (load the checkpoint at bf16), ``int4`` -> ``nf4`` (4-bit,
    OpenRAL Pro). Any other dtype raises rather than loading something else
    (CLAUDE.md §1.4).

    Example:
        >>> from openral_core import QuantizationDtype
        >>> sidecar_token_for_dtype(QuantizationDtype.BF16, what="qwen")
        'none'
    """
    token = _HF_SIDECAR_TOKENS.get(dtype.value)
    if token is None:
        raise ROSConfigError(
            f"{what}: its sidecar loads bf16 or int4 (NF4), not {dtype.value!r}; declare one "
            "of those in quantization.dtype / quantization.variants"
        )
    return token


def runtime_dtype_for_manifest(manifest: RSkillManifest) -> QuantizationDtype:
    """Resolve the dtype a manifest-built backend loads, refusing sub-16-bit without Pro.

    For the backends that load an rSkill's checkpoint without the policy resolver
    (the reward monitors, the scene VLM, the manifest detector and segmenter). The dtype is
    ``quantization.runtime_dtype``: ``pro_default`` when OpenRAL Pro's quantization
    module is installed, else ``quantization.dtype`` (ADR-0139). The per-run
    ``$OPENRAL_QUANTIZATION_DTYPE`` override is a policy-family knob and is not
    read here, matching the reward VRAM preflight (``assert_vla_reward_fits``).

    Reads the manifest only, so building a backend needs no Hub access. The dtype cannot
    vouch for the checkpoint: the backend calls :func:`require_pro_for_checkpoint` on the
    source it opens, right before it opens it.

    Args:
        manifest: The rSkill manifest.

    Returns:
        The resolved dtype; load :func:`manifest_weights_source` for it.

    Raises:
        ROSConfigError: As :func:`require_pro_for_dtype`.
    """
    pro = pro_quantization_installed()
    # ``QuantizationDtype(...)``: a ``model_copy`` may carry the plain string.
    dtype = QuantizationDtype(manifest.quantization.runtime_dtype(pro_installed=pro))
    log.info(
        "quantization.resolved",
        dtype=dtype.value,
        source="manifest_pro"
        if dtype != QuantizationDtype(manifest.quantization.dtype)
        else "manifest",
        skill=manifest.name,
    )
    require_pro_for_dtype(dtype, what=f"rSkill {manifest.name!r}")
    return dtype


def require_pro_for_manifest(manifest: RSkillManifest) -> QuantizationDtype:
    """:func:`runtime_dtype_for_manifest`, plus the check of every checkpoint it loads.

    For a caller that loads the weights of a pinned skill right after. A
    manifest may say ``bf16`` while the checkpoint it selects is quantized upstream.

    Raises:
        ROSConfigError: As :func:`require_pro_for_dtype` and
            :func:`require_pro_for_checkpoint`.
    """
    dtype = runtime_dtype_for_manifest(manifest)
    for source in manifest_checkpoints(manifest, manifest.weights_uri_for(dtype)):
        require_pro_for_checkpoint(source, what=f"rSkill {manifest.name!r}")
    return dtype


def manifest_checkpoints(manifest: RSkillManifest, weights_uri: str | None) -> list[str]:
    """Every checkpoint a manifest loads when it loads ``weights_uri``.

    The weights (else ``source_repo``) and the base model under an adapter.
    """
    return [uri for uri in (weights_uri or manifest.source_repo, manifest.base_weights_uri) if uri]


def manifest_weights_source(manifest: RSkillManifest, dtype: QuantizationDtype) -> str:
    """What a manifest-built backend loads at ``dtype``: ``<repo>[@<rev>]`` or a local path.

    ``weights_uri_for(dtype)``, else ``source_repo``. A ``local://`` one is loaded from
    there, never swapped for ``source_repo``.

    Raises:
        ROSConfigError: The manifest names no checkpoint, or its ``local://`` path is missing.

    Example:
        >>> from openral_core import RSkillManifest
        >>> m = RSkillManifest.from_yaml("rskills/robometer-4b/rskill.yaml")
        >>> manifest_weights_source(m, QuantizationDtype.BF16).partition("@")[0]
        'robometer/Robometer-4B'
    """
    uri = manifest.weights_uri_for(dtype) or manifest.source_repo
    if not uri:
        raise ROSConfigError(f"rSkill {manifest.name!r} has no weights_uri or source_repo to load")
    if not uri.startswith("local://"):
        return uri.removeprefix("hf://")
    path = Path(uri.removeprefix("local://")).absolute()
    if not path.exists():
        raise ROSConfigError(f"rSkill {manifest.name!r}: {uri} is not on disk (looked at {path})")
    return str(path)


def _read_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError) as exc:
        raise ROSConfigError(f"{path}: cannot read the checkpoint config: {exc}") from exc
    if not isinstance(config, dict):
        raise ROSConfigError(f"{path}: the checkpoint config is not a JSON object")
    return config


def _checkpoint_config(  # noqa: PLR0911  # reason: one return per place it can be, or not be
    source: str, subfolder: str = "", *, file: str = "config.json"
) -> tuple[dict[str, Any] | None, bool]:
    """A checkpoint's ``config.json``, or another JSON file, from a local dir or the HF Hub.

    The second value is ``False`` when it could not be looked up.
    """
    raw = source.removeprefix("local://")
    local = Path(raw)
    if local.is_dir():
        config = local / subfolder / file
        return (_read_config(config) if config.is_file() else None), True
    if local.is_file() or source.startswith("local://"):
        return None, True  # a file, or relative to another cwd: no config to read
    repo, _, revision = raw.removeprefix("hf://").partition("@")
    try:
        import httpx  # noqa: PLC0415  # reason: optional at import, comes with huggingface_hub
        from huggingface_hub import (  # noqa: PLC0415  # reason: optional at import
            get_hf_file_metadata,
            hf_hub_download,
            hf_hub_url,
            try_to_load_from_cache,
        )
        from huggingface_hub.errors import (  # noqa: PLC0415  # reason: optional at import
            EntryNotFoundError,
            HFValidationError,
            LocalEntryNotFoundError,
        )
    except ImportError:
        log.warning("quantization.checkpoint_unchecked", source=source, reason="no huggingface_hub")
        return None, False
    name = f"{subfolder}/{file}" if subfolder else file
    try:
        if _COMMIT_SHA.fullmatch(revision):
            known = try_to_load_from_cache(repo, name, revision=revision)
            if known is not None:  # its path, or the note that the commit has no such file
                return (_read_config(Path(known)) if isinstance(known, str) else None), True
        # Without an answer the download would ask six times, for 23 s.
        with contextlib.suppress(EntryNotFoundError):  # the download notes that in the cache
            get_hf_file_metadata(hf_hub_url(repo, name, revision=revision or None))
        downloaded = hf_hub_download(repo, name, revision=revision or None)
    except (httpx.HTTPError, OSError, EntryNotFoundError, HFValidationError) as exc:
        if isinstance(exc, (EntryNotFoundError, HFValidationError)) and not isinstance(
            exc, LocalEntryNotFoundError
        ):
            return None, True  # it has no config.json, or is no repo id (``_hub_tensors`` says so)
        # Offline, unreachable, private or missing. huggingface_hub reads its cache after most
        # network failures but not after a proxy refusal (``httpx.ProxyError``), so ask again.
        # Without a cached config the safetensors headers still answer (``_hub_tensors``).
        try:
            downloaded = hf_hub_download(
                repo, name, revision=revision or None, local_files_only=True
            )
        except LocalEntryNotFoundError:
            if try_to_load_from_cache(repo, name, revision=revision or None) is not None:
                return None, True  # an earlier start noted that the commit has no such file
            log.warning("quantization.checkpoint_unchecked", source=source, reason=repr(exc))
            return None, False
    return _read_config(Path(downloaded)), True


#: Weight files whose stored types cannot be read without running or unpickling them.
_OPAQUE_WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".gguf", ".engine", ".plan")
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def _files_under(root: Path, subfolder: str) -> list[str]:
    """Every file in ``subfolder``; a folder that several links lead to is read once."""
    found: list[str] = []
    seen: set[Path] = set()
    folders = [root / subfolder]
    while folders:
        folder = folders.pop()
        real = folder.resolve()
        if real in seen or not folder.is_dir():
            continue
        seen.add(real)
        for entry in folder.iterdir():
            if entry.is_dir():
                folders.append(entry)
            elif entry.is_file():
                found.append(entry.relative_to(root).as_posix())
    return found


def _in_folder(files: Iterable[str], subfolder: str) -> list[str]:
    return [name for name in files if not subfolder or name.startswith(f"{subfolder}/")]


def _weights_present(root: Path, subfolder: str, *, loader: Loader) -> bool:
    """Whether a cached folder holds a loader's weight file, with every shard of it."""
    named = local_weight_files(root, subfolder, guess=False, loader=loader)
    if not named:
        files = _files_under(root, subfolder)
        return not any(f.endswith(".safetensors") for f in files) and any(
            f.endswith(_OPAQUE_WEIGHT_SUFFIXES) for f in files
        )
    return all((root / name).is_file() for name in named)


def _opened_weights_present(
    root: Path, subfolder: str, *, loader: Loader, lora: bool = False
) -> bool:
    """Whether a cached folder holds the file a load of ``subfolder`` opens, or all its shards.

    Stricter than ``_weights_present``: a LoRA beside a missing model, a model in a folder
    further down or a stray ``.bin`` is not what the load opens, so it would fetch the model
    unchecked. ``lora``: the folder is the adapter of a LoRA skill, which opens only that file.
    """
    folder = root / subfolder
    if not folder.is_dir():
        return False
    files = [p.relative_to(root).as_posix() for p in folder.iterdir() if p.is_file()]
    adapter = (folder / _ADAPTER_FILE).relative_to(root).as_posix()
    if lora:
        return adapter in files

    def read(name: str) -> bytes | None:
        return (root / name).read_bytes() if (root / name).is_file() else None

    model = [name for name in files if name != adapter]
    named = checkpoint_weight_files(model, read, subfolder, guess=False, loader=loader)
    if named or loader == "lerobot":
        return bool(named) and all((root / name).is_file() for name in named)
    return not any(name.endswith(".safetensors") for name in files) and any(
        Path(name).name.startswith("pytorch_model") and name.endswith(".bin") for name in files
    )


def _log_opaque_weights(source: str, files: Iterable[str]) -> None:
    opaque = sorted(f for f in files if f.endswith(_OPAQUE_WEIGHT_SUFFIXES))
    if opaque:
        log.warning("quantization.weights_not_inspectable", source=source, files=opaque[:5])


def _add_entries(entries: dict[str, Any], file: str, more: Mapping[str, Any]) -> None:
    """Add one file's entries; a name another file has too is kept as ``<file>:<name>``."""
    for name, entry in more.items():
        entries[f"{file}:{name}" if name in entries else name] = entry


def _checkpoint_tensors(
    source: str, subfolder: str, *, loader: Loader
) -> tuple[dict[str, Any], bool]:
    """The safetensors header entries of a local or Hub checkpoint; tensor data is not read.

    The second value is ``False`` when not every file could be looked up.
    """
    raw = source.removeprefix("local://")
    local = Path(raw)
    if local.is_file():
        if local.suffix == ".safetensors":
            return read_safetensors_entries(local), True
        _log_opaque_weights(source, [local.name])
        return {}, True
    if local.is_dir():
        return _directory_tensors(source, local, subfolder, loader=loader)
    if source.startswith("local://"):
        return {}, False  # not there (yet)
    return _hub_tensors(source, subfolder, loader=loader)


def _cached_snapshot(
    repo: str, revision: str | None, subfolder: str, *, loader: Loader
) -> tuple[Path | None, bool | None]:
    """The cached snapshot folder, if any, and whether it has every weight file a load reads.

    ``None`` when the cache has no file list of the repo, so a part looks like the whole.
    """
    from huggingface_hub import snapshot_download  # noqa: PLC0415  # reason: optional at import
    from huggingface_hub.errors import (  # noqa: PLC0415  # reason: optional at import
        HFValidationError,
        LocalEntryNotFoundError,
    )

    try:
        root = Path(snapshot_download(repo, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError as exc:
        # ``IncompleteSnapshotError`` names the folder. OpenRAL's own download skips
        # ``*.md``, so that is the usual answer for a checkpoint that is all there.
        partial = getattr(exc, "snapshot_path", None)
        if not partial:
            return None, None
        root = Path(partial)
    except (HFValidationError, OSError):
        return None, None
    try:
        from huggingface_hub import (  # noqa: PLC0415  # reason: absent from older clients
            get_cached_repo_tree,
        )
        from huggingface_hub.errors import (  # noqa: PLC0415  # reason: as above
            CachedRepoTreeNotFoundError,
        )
    except ImportError:
        return root, None
    try:
        listed = [entry.path for entry in get_cached_repo_tree(repo, revision=revision)]
    except CachedRepoTreeNotFoundError:
        return root, None

    def read(name: str) -> bytes | None:
        return (root / name).read_bytes() if (root / name).is_file() else None

    needed = checkpoint_weight_files(listed, read, subfolder, loader=loader)
    return root, all((root / name).is_file() for name in needed)


def _hub_refusal(source: str, exc: Exception) -> ROSConfigError:
    return ROSConfigError(
        f"{source}: the Hub refused to show the weight types, so they cannot be "
        "checked. For a private or gated repo, accept its terms and log in with "
        f"`hf auth login`; otherwise retry in a few minutes. The Hub said: {exc}"
    )


def checkpoint_at_commit(source: str) -> str | None:
    """``source`` with a branch, a tag or no revision replaced by the commit it names now.

    The check and the load ask the Hub at different times, and a branch can move in between.
    ``None`` when neither the Hub nor the cache can say which commit it is.

    Raises:
        ROSConfigError: The Hub answers with an error and the cache does not know either.
    """
    local = Path(source.removeprefix("local://"))
    if source.startswith("local://") or local.exists():
        return source
    base, _, revision = source.partition("@")
    if _COMMIT_SHA.fullmatch(revision):
        return source
    repo = base.removeprefix("hf://")
    try:
        import httpx  # noqa: PLC0415  # reason: optional at import, comes with huggingface_hub
        from huggingface_hub import HfApi, errors  # noqa: PLC0415  # reason: as above
    except ImportError:
        log.warning("quantization.checkpoint_unchecked", source=source, reason="no huggingface_hub")
        return None
    api = HfApi()
    # Not an ``OSError``; absent from older clients.
    unresolved: type[Exception] = getattr(errors, "RevisionResolutionError", OSError)
    commit: str | None
    try:
        if hasattr(api, "resolve_revision"):  # it also notes the commit for an offline start
            commit = api.resolve_revision(repo, revision=revision or None).resolved
        else:  # an older client
            commit = api.model_info(repo, revision=revision or None).sha
    except (httpx.HTTPError, errors.HFValidationError, OSError, unresolved) as exc:
        cached, _ = _cached_snapshot(repo, revision or None, "", loader="transformers")
        if cached is None:
            if isinstance(exc, errors.HfHubHTTPError):
                raise _hub_refusal(source, exc) from exc
            log.warning("quantization.checkpoint_unchecked", source=source, reason=repr(exc))
            return None
        commit = cached.name
    log.info("quantization.checkpoint_commit", source=source, commit=commit)
    return f"{base}@{commit}"


def _hub_tensors(source: str, subfolder: str, *, loader: Loader) -> tuple[dict[str, Any], bool]:
    """The header entries of a Hub checkpoint, and whether every file could be looked up.

    ``source`` names a commit (:func:`checkpoint_at_commit`). One known to be whole in the cache is
    read there. Otherwise only the headers are fetched, a range request per file. A Hub that
    answers with an error may still serve the download that follows, so that is refused
    unless the cache can load.
    """
    repo, _, revision = source.removeprefix("hf://").partition("@")
    try:
        import httpx  # noqa: PLC0415  # reason: optional at import, comes with huggingface_hub
        from huggingface_hub import (  # noqa: PLC0415  # reason: optional at import
            HfApi,
            hf_hub_download,
        )
        from huggingface_hub.errors import (  # noqa: PLC0415  # reason: optional at import
            HfHubHTTPError,
            HFValidationError,
            SafetensorsParsingError,
        )
    except ImportError:
        return {}, False  # ``_checkpoint_config`` has warned
    cached, whole = _cached_snapshot(repo, revision, subfolder, loader=loader)
    if cached is not None and whole:
        return _directory_tensors(source, cached, subfolder, loader=loader)
    try:
        api = HfApi()
        files = _in_folder(api.list_repo_files(repo, revision=revision), subfolder)

        def read(name: str) -> bytes:
            return Path(hf_hub_download(repo, name, revision=revision)).read_bytes()

        entries: dict[str, Any] = {}
        for name in checkpoint_weight_files(files, read, subfolder, loader=loader):
            header = api.parse_safetensors_file_metadata(repo, name, revision=revision)
            more = {
                key: {"dtype": str(info.dtype), "shape": list(info.shape)}
                for key, info in header.tensors.items()
            }
            _add_entries(entries, name, more)
    except (HfHubHTTPError, HFValidationError, httpx.HTTPError, OSError) as exc:
        present = cached is not None and (
            whole is None and _weights_present(cached, subfolder, loader=loader)
        )
        if isinstance(exc, HfHubHTTPError) and not present:
            raise _hub_refusal(source, exc) from exc
        if cached is not None:
            log.warning("quantization.checkpoint_partly_checked", source=source, reason=repr(exc))
            return _directory_tensors(source, cached, subfolder, loader=loader)[0], False
        # Unreachable, or not a Hub repo: the load that follows fails the same way.
        log.warning("quantization.checkpoint_unchecked", source=source, reason=repr(exc))
        return {}, False
    except (
        SafetensorsParsingError,
        ValueError,
        TypeError,
        AttributeError,
        RecursionError,
    ) as exc:
        raise ROSConfigError(f"{source}: cannot read a safetensors header: {exc}") from exc
    if not entries:
        _log_opaque_weights(source, files)
    return entries, True


def _directory_tensors(
    source: str, root: Path, subfolder: str, *, loader: Loader
) -> tuple[dict[str, Any], bool]:
    """The header entries of a folder, and whether every file a load opens is there."""
    entries: dict[str, Any] = {}
    names = local_weight_files(root, subfolder, loader=loader)
    present = [name for name in names if (root / name).is_file()]
    for name in present:  # without a shard the load fails; the others still count
        _add_entries(entries, name, read_safetensors_entries(root / name))
    if not entries:
        _log_opaque_weights(source, _files_under(root, subfolder))
    return entries, present == names


def _refuse_low_bit(found: Mapping[str, str], source: str, *, what: str) -> None:
    if not found:
        return
    name, stored = next(iter(found.items()))
    raise ROSConfigError(
        f"{what}: {source} stores {len(found)} weights in {'/'.join(sorted(set(found.values())))} "
        f"(for example {name!r}: {stored}), whatever dtype it declares. Weights of 8 bits or "
        "fewer need the OpenRAL Pro quantization package (ADR-0123); open OpenRAL runs fp32, "
        "fp16 and bf16. Install OpenRAL Pro, or point at a 16/32-bit checkpoint." + _pro_status()
    )


def require_pro_for_onnx(path: str | Path, *, what: str) -> None:
    """Refuse an ONNX model that stores weights of 8 bits or fewer without Pro.

    Reads the graph (:func:`openral_rskill.weight_types.low_bit_onnx_weights`), not the
    manifest dtype or the file name.

    Args:
        path: The ``.onnx`` file about to be loaded.
        what: Names the load for the error.

    Raises:
        ROSConfigError: The model stores such weights, or cannot be read, and the Pro
            module is absent.
    """
    if pro_quantization_installed():
        return
    _refuse_low_bit(low_bit_onnx_weights(path), str(path), what=what)


class CheckedCheckpoint(NamedTuple):
    """What :func:`require_pro_for_checkpoint` checked.

    Attributes:
        source: The checkpoint to load: the one asked for, with a branch, a tag or no revision
            replaced by the commit that was checked. The branch may have moved since.
        finished: ``False`` when not every weight file could be read: the Hub could not be
            reached and the cache does not hold all of them, or a local folder lacks one.
            Nothing was refused, but the check has to run again before the next load.
    """

    source: str
    finished: bool


def require_pro_for_checkpoint(
    source: str, *, what: str, subfolder: str = "", loader: Loader = "transformers"
) -> CheckedCheckpoint:
    """Refuse a checkpoint whose weights are 8 bits or fewer without Pro.

    Checks the ``quantization_config`` of its ``config.json``, then the types its
    safetensors headers store (or the graph, for an ``.onnx`` file). Pickled weights
    (``.pt``, ``.bin``) and engine plans have no readable header: they are logged
    (``quantization.weights_not_inspectable``) and not refused.

    Args:
        source: ``hf://org/repo[@rev]``, ``org/repo``, ``local:///dir`` or a dir or file path.
        what: Names the load for the error.
        subfolder: The one folder of the checkpoint that is loaded; ``""`` checks all of it.
        loader: What loads it: which weight files count where a folder has several
            (:func:`openral_rskill.weight_files.checkpoint_weight_files`).

    Returns:
        The checkpoint to load, and whether the check finished.

    Raises:
        ROSConfigError: The checkpoint is quantized, or cannot be read, or the Hub answers
            with an error and the weights are not cached; and the Pro module is absent.
    """
    if pro_quantization_installed():
        return CheckedCheckpoint(source, finished=True)
    local = Path(source.removeprefix("local://"))
    if local.suffix == ".onnx" and local.is_file():
        require_pro_for_onnx(local, what=what)
        return CheckedCheckpoint(source, finished=True)
    commit = checkpoint_at_commit(source)
    if commit is None:  # logged; the load that follows cannot reach the Hub either
        return CheckedCheckpoint(source, finished=False)
    config, config_read = _checkpoint_config(commit, subfolder)
    quant = (config or {}).get("quantization_config")
    if quant:
        method = quant.get("quant_method", "unknown") if isinstance(quant, dict) else "unknown"
        raise ROSConfigError(
            f"{what}: checkpoint {commit} is quantized ({method}). Quantized checkpoints need "
            "the OpenRAL Pro quantization package (ADR-0123); open OpenRAL runs fp32, fp16 and "
            "bf16. Install OpenRAL Pro, or point at a 16/32-bit checkpoint." + _pro_status()
        )
    tensors, tensors_read = _checkpoint_tensors(commit, subfolder, loader=loader)
    _refuse_low_bit(low_bit_safetensors_weights(tensors), commit, what=what)
    return CheckedCheckpoint(commit, finished=config_read and tensors_read)


def require_finished_check(
    source: str, *, what: str, subfolder: str = "", loader: Loader = "transformers"
) -> str:
    """:func:`require_pro_for_checkpoint` right before a load, by a library or a sidecar.

    The load may reach the Hub after the check did not, so an unfinished check is no answer:
    the Hub has to answer, or the cache has to hold the weights. Offline use stays possible.

    Args:
        source: As in ``require_pro_for_checkpoint``.
        what: As in ``require_pro_for_checkpoint``.
        subfolder: As in ``require_pro_for_checkpoint``.
        loader: As in ``require_pro_for_checkpoint``.

    Returns:
        The checkpoint to load, at the commit that was checked.

    Raises:
        ROSConfigError: As ``require_pro_for_checkpoint``, or not every weight file could be
            checked.
    """
    commit, finished = require_pro_for_checkpoint(
        source, what=what, subfolder=subfolder, loader=loader
    )
    if finished:
        return commit
    local = commit.startswith("local://") or Path(commit).exists()
    repo, _, revision = commit.removeprefix("hf://").partition("@")
    cached = None if local else _cached_snapshot(repo, revision or None, "", loader=loader)[0]
    if (
        cached is None
        or not (cached / subfolder / "config.json").is_file()
        or not _opened_weights_present(cached, subfolder, loader=loader)
        # What is there by now: a download may have ended since the check above.
        or not require_pro_for_checkpoint(
            str(cached), what=what, subfolder=subfolder, loader=loader
        ).finished
    ):
        download = f"hf download {repo}" + (f" --revision {revision}" if revision else "")
        raise ROSConfigError(
            f"{what}: not every weight file of {commit} could be checked for weights of 8 bits "
            "or fewer (ADR-0123). "
            + (
                "A file is missing on disk."
                if local
                else f"Try again when the Hub can be reached, or download it first: {download}"
            )
        )
    # That folder has been checked, and a sidecar opens the same files. It is named after its
    # commit; ``revision`` may be a branch that moves.
    return f"{commit.partition('@')[0]}@{cached.name}"


#: What a checkpoint says about its inputs and outputs: the features and their sizes, the
#: chunk length, the image size, the tokenizer, the normalisation, the adapter's base model.
_DESCRIPTIONS = (
    "config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "adapter_config.json",
)
#: Keys that differ between two precisions of one policy and change neither.
_PRECISION_OR_ORIGIN = frozenset(
    {
        "dtype", "torch_dtype", "device", "transformers_version", "_name_or_path", "repo_id",
        "pretrained_path", "pretrained_revision", "push_to_hub", "private", "license", "tags",
    }
)  # fmt: skip


def _described(value: object) -> object:
    if isinstance(value, dict):
        return _description(value)
    return [_described(item) for item in value] if isinstance(value, list) else value


def _description(config: Mapping[str, object]) -> dict[str, object]:
    return {k: _described(v) for k, v in config.items() if k not in _PRECISION_OR_ORIGIN}


def require_own_files(
    manifest: RSkillManifest, variant: str, default: str | None, extra: Mapping[str, object]
) -> None:
    """Refuse a variant's own weights when the manifest may describe the default ones.

    A manifest has one set of processors, statistics and contracts for all its variants. Read
    with another checkpoint's normalisation, a policy moves the robot to the wrong place
    without an error. So every file the manifest names must be in the variant's checkpoint, and
    the two checkpoints must describe the same policy.

    Args:
        manifest: The rSkill.
        variant: The selected variant's ``weights_uri``.
        default: The checkpoint the rSkill loads without the variant.
        extra: The run's adapter settings, on top of the manifest's ``policy_extras``.

    Raises:
        ROSConfigError: A processor, a statistics file or another Hub file is from elsewhere,
            or the checkpoints differ or cannot be compared.
    """
    what = f"rSkill {manifest.name!r}"
    hint = "Publish these weights as an rSkill of their own."
    named = {k: v for k, v in {**manifest.policy_extras, **extra}.items() if isinstance(v, str)}
    files = {f"policy_extras.{key}": uri for key, uri in named.items() if uri.startswith("hf://")}
    if manifest.processors is not None:
        files["processors.preprocessor_uri"] = str(manifest.processors.preprocessor_uri)
        files["processors.postprocessor_uri"] = str(manifest.processors.postprocessor_uri)
    elif manifest.dataset_uri and "norm_stats" not in named and manifest.model_family == "nat_vla":
        files["dataset_uri"] = manifest.dataset_uri  # its statistics normalise the actions
    for key, uri in files.items():
        if not uri.startswith(f"{variant}/"):
            raise ROSConfigError(
                f"{what}: the selected variant loads {variant}, but {key} is {uri}, which "
                f"belongs to other weights; a wrong normalisation moves the robot wrongly. {hint}"
            )
    for file in _DESCRIPTIONS:
        (own, own_read), (other, other_read) = (
            _checkpoint_config(source, file=file) if source else (None, False)
            for source in (variant, default)
        )
        if not (own_read and other_read) or (file == "config.json" and None in (own, other)):
            raise ROSConfigError(
                f"{what}: the {file} of the selected variant {variant} cannot be compared with "
                f"the one of {default}, so nothing shows that the manifest fits it. {hint}"
            )
        mine, theirs = _description(own or {}), _description(other or {})
        wrong = sorted(k for k in {*mine, *theirs} if mine.get(k) != theirs.get(k))
        if wrong:
            raise ROSConfigError(
                f"{what}: the selected variant {variant} and the default {default} differ in "
                f"{file}: {', '.join(wrong[:8])}. The manifest describes the default. {hint}"
            )
