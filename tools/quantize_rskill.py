r"""Quantize a lerobot policy and upload the result to the HuggingFace Hub.

Policy-agnostic counterpart to the in-process fast-path in
``openral_sim._quantization``. Loads any lerobot policy via
``from_pretrained``, quantizes in place, saves ``model.safetensors`` +
``quantization_metadata.json``, and uploads to a target rSkill repo. The
adapter's ``load_prequantized_state_for_rskill`` detects the metadata
sentinel and skips the on-line nf4 conversion
(``openral_sim._quantization.quantize_nf4_in_place``, ~90 s/checkpoint
on a 4070-mobile) on every subsequent launch by installing the packed
weights directly via ``install_prequantized_linears``.

Not part of CI — a one-shot Hub-mutating tool gated on ``HF_TOKEN``. Upload
is bandwidth-bound: ~15-30 min on home WiFi for a ~2 GiB nf4 bundle.

Usage::

    HF_TOKEN=<your-token> uv run --all-packages python tools/quantize_rskill.py \\
        --source <local-or-hf-lerobot-policy> \\
        --target <hf-org>/<rskill-id>-nf4

For a different policy, point ``--policy-class`` at its modeling class::

    HF_TOKEN=<your-token> uv run --all-packages python tools/quantize_rskill.py \\
        --source <hf-org>/<smolvla-finetune> \\
        --target <hf-org>/<smolvla-finetune>-nf4 \\
        --policy-class lerobot.policies.smolvla.modeling_smolvla.SmolVLAPolicy
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, get_token, snapshot_download
from openral_cli._hf_publish import (
    commit_on_head,
    left_out_note,
    license_files,
    only_these_files,
    publishable_files,
    published_file,
    refuse_device_bound_artifacts,
)
from openral_cli._rskill_readme import _parse_frontmatter
from openral_core.exceptions import ROSConfigError
from safetensors.torch import save_file


def _resolve_policy_class(dotted: str) -> type:
    """Import ``module.attr`` and return the resolved class.

    Args:
        dotted: Fully qualified dotted path, e.g.
            ``lerobot.policies.pi05.modeling_pi05.PI05Policy``.
    """
    if "." not in dotted:
        raise ValueError(
            f"--policy-class must be a dotted path 'package.module.ClassName', got {dotted!r}"
        )
    mod_name, _, attr = dotted.rpartition(".")
    module = importlib.import_module(mod_name)
    return getattr(module, attr)  # type: ignore[no-any-return]  # reason: getattr returns Any


def _load_lerobot_policy(source_repo: str, policy_class: type) -> Any:
    """Load a lerobot ``PreTrainedPolicy`` checkpoint onto CPU in bf16.

    The default path: every lerobot policy exposes ``from_pretrained`` and a
    matching ``PreTrainedConfig``. Construction is forced onto CPU so the
    quantize / cast steps run before any device transfer.
    """
    from lerobot.configs.policies import PreTrainedConfig

    cfg = PreTrainedConfig.from_pretrained(source_repo)
    cfg.device = "cpu"
    if hasattr(cfg, "compile_model"):
        cfg.compile_model = False

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        # `from_pretrained` is a contract every lerobot PreTrainedPolicy
        # exposes, but the base class isn't in this module's stubs so
        # mypy sees `type` here.
        return policy_class.from_pretrained(source_repo, config=cfg)  # type: ignore[attr-defined]
    finally:
        torch.set_default_dtype(prev_dtype)


# Loading a ``trust_remote_code`` model executes ``modeling_*.py`` shipped in
# the source repo — a remote-code-execution sink (security audit 2026-06, C3).
# Only the project's own HF org is trusted by default; extend via
# OPENRAL_TRUSTED_REMOTE_CODE_ORGS (comma-separated), or acknowledge an untrusted
# repo for one run with OPENRAL_ALLOW_REMOTE_CODE=1.
_DEFAULT_TRUSTED_REMOTE_CODE_ORGS = frozenset({"openral"})
_TRUSTED_ORGS_ENV = "OPENRAL_TRUSTED_REMOTE_CODE_ORGS"
_ALLOW_REMOTE_CODE_ENV = "OPENRAL_ALLOW_REMOTE_CODE"


def _require_trusted_remote_code(source_repo: str) -> None:
    """Refuse ``--trust-remote-code`` for repos outside the trusted-org allowlist.

    Executing a repo's custom code is RCE; gate it like the runtime molmoact2
    loader. A local source path (already on the operator's disk) is exempt — the
    supply-chain threat is *remote* unverified repos. Hard-blocks an untrusted HF
    org unless ``OPENRAL_ALLOW_REMOTE_CODE=1`` acknowledges the one-off risk.

    Args:
        source_repo: The ``--source`` value (HF repo id or local path).

    Raises:
        ValueError: If the source org is not trusted and the override env is unset.
    """
    if os.path.isabs(source_repo) or os.path.exists(source_repo):
        return  # local checkpoint — operator-controlled, not a remote-supply-chain risk
    repo = source_repo.removeprefix("hf://")
    org = repo.split("/", 1)[0].split("@", 1)[0].lower()
    trusted = set(_DEFAULT_TRUSTED_REMOTE_CODE_ORGS)
    trusted.update(
        o.strip().lower() for o in os.environ.get(_TRUSTED_ORGS_ENV, "").split(",") if o.strip()
    )
    if org in trusted:
        return
    if os.environ.get(_ALLOW_REMOTE_CODE_ENV) == "1":
        print(
            f"[quantize] WARNING: --trust-remote-code executing custom code from untrusted "
            f"org {org!r} ({source_repo}); allowed by {_ALLOW_REMOTE_CODE_ENV}=1.",
            flush=True,
        )
        return
    raise ValueError(
        f"--trust-remote-code would execute custom code from '{source_repo}', whose org "
        f"{org!r} is not in the trusted set ({sorted(trusted)}). This is a remote-code-execution "
        f"risk. Add the org to {_TRUSTED_ORGS_ENV} (comma-separated) if you trust it, or set "
        f"{_ALLOW_REMOTE_CODE_ENV}=1 to acknowledge the risk for this run."
    )


def _load_transformers_model(
    source_repo: str,
    *,
    trust_remote_code: bool,
    auto_class: str,
) -> Any:
    """Load a transformers custom-code checkpoint on CPU.

    Escape hatch for action-reasoning models shipped as transformers
    custom-code (e.g. ``allenai/MolmoAct2-LIBERO``, arch ``molmoact2``,
    ~5.5B params) rather than lerobot policies. ``quantize_nf4_in_place``
    works on any ``torch.nn.Module``, so the rest of the pipeline is unchanged.
    """
    if trust_remote_code:
        _require_trusted_remote_code(source_repo)

    if auto_class == "AutoModel":
        from transformers import AutoModel

        model_cls = AutoModel
    elif auto_class == "AutoModelForImageTextToText":
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText
    else:  # pragma: no cover — argparse choices guard this path
        raise ValueError(f"Unsupported transformers auto class: {auto_class!r}")

    return model_cls.from_pretrained(
        source_repo,
        torch_dtype=torch.bfloat16,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )


def _build_policy_and_quantize(
    source_repo: str,
    *,
    device: str,
    policy_class: type | None,
    loader: str,
    trust_remote_code: bool,
    transformers_auto_class: str,
    scheme: str,
    min_params: int,
) -> tuple[Any, str]:
    """Load the source checkpoint and apply the in-place quantization.

    Returns the policy and the resolved HF Hub revision so the upload
    metadata can pin it.

    Args:
        loader: ``"lerobot"`` (default) loads via ``policy_class.from_pretrained``;
            ``"transformers"`` loads via ``AutoModelForImageTextToText`` for
            custom-code action-reasoning models (e.g. MolmoAct2). The quantize /
            save / upload steps are loader-agnostic.
        trust_remote_code: Forwarded to the transformers loader; required for
            ``custom_code`` models.
    """
    # Defer heavy imports so ``-h`` is cheap.
    from openral_rskill.quantization_gate import pro_quantization

    pro = pro_quantization(what="tools/quantize_rskill.py")
    quantize_int8_in_place, quantize_nf4_in_place = (
        pro.quantize_int8_in_place,
        pro.quantize_nf4_in_place,
    )

    print(f"[quantize] loading {source_repo} (bf16, CPU, loader={loader})...", flush=True)
    t0 = time.perf_counter()
    if loader == "transformers":
        policy = _load_transformers_model(
            source_repo,
            trust_remote_code=trust_remote_code,
            auto_class=transformers_auto_class,
        )
    else:
        if policy_class is None:  # pragma: no cover — guarded in main()
            raise ValueError("loader='lerobot' requires a resolved --policy-class")
        policy = _load_lerobot_policy(source_repo, policy_class)
    print(f"[quantize] load: {time.perf_counter() - t0:.1f} s", flush=True)

    # Cast every fp32 leaf to bf16 so non-Linear bits don't mix dtypes
    # with bnb's bf16 compute path.
    for p in policy.parameters():
        if p.dtype == torch.float32:
            p.data = p.data.to(torch.bfloat16)
    for b in policy.buffers():
        if b.dtype == torch.float32:
            b.data = b.data.to(torch.bfloat16)

    print(f"[quantize] rewriting Linear -> {scheme} (min_params={min_params:_}) ...", flush=True)
    t0 = time.perf_counter()
    if scheme == "nf4":
        quantize_nf4_in_place(
            policy,
            torch=torch,
            compute_dtype=torch.bfloat16,
            min_params=min_params,
        )
    elif scheme == "int8":
        # LLM.int8 (bnb.nn.Linear8bitLt) — upload-only; the runtime adapter
        # does not yet consume this pack. To wire it: add
        # install_prequantized_int8_linears in openral_sim._quantization and
        # call it from the pi05 adapter before pointing weights_uri here.
        # compute_dtype=bf16 mirrors the nf4 path. threshold /
        # new_modules_on_meta keep their helper defaults (LLM.int8 paper
        # threshold 6.0, no accelerate wrap).
        quantize_int8_in_place(
            policy,
            torch=torch,
            compute_dtype=torch.bfloat16,
            min_params=min_params,
        )
    else:
        raise NotImplementedError(
            f"Quantization scheme {scheme!r} is not implemented yet. "
            "Wired schemes today: 'nf4', 'int8'. Add a sibling helper in "
            "openral_sim._quantization for new schemes."
        )

    # Move to the requested device so bitsandbytes packs the 4-bit
    # weights (it defers until the first `.to(device)`).
    policy = policy.to(device=device)
    policy.eval()
    print(f"[quantize] convert + move: {time.perf_counter() - t0:.1f} s", flush=True)

    # Resolve the HEAD revision so the manifest can pin it. Local converted
    # checkpoints (the default RoboCasa π0.5 flow) are not Hub repos.
    if os.path.exists(source_repo):
        revision = f"local:{Path(source_repo).resolve()}"
    else:
        info = HfApi().repo_info(source_repo, repo_type="model")
        revision = info.sha or "main"
    return policy, revision


def _save_state(
    policy: Any,  # reason: lerobot policy classes share no common base
    out_dir: Path,
    *,
    source_repo: str,
    revision: str,
    policy_class_dotted: str,
    scheme: str,
    min_params: int,
    metadata_source_repo: str | None = None,
    metadata_source_revision: str | None = None,
) -> None:
    """Dump the quantized state dict + metadata into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)

    state = policy.state_dict()
    # safetensors needs every value to be a plain torch.Tensor. bnb's
    # Params4bit serialises into multiple state-dict entries (.weight is
    # the packed uint8 tensor; absmax / quant_map / nested params are
    # added under sibling keys). Any non-tensor entry (e.g. a
    # quant_state object dropped in by older bnb) gets dropped with a
    # clear log.
    cleaned: dict[str, torch.Tensor] = {}
    dropped: list[str] = []
    for k, v in state.items():
        if isinstance(v, torch.Tensor):
            cleaned[k] = v.contiguous().cpu()
        else:
            dropped.append(k)
    if dropped:
        print(f"[quantize] dropped {len(dropped)} non-tensor entries: {dropped[:5]}...", flush=True)

    out_path = out_dir / "model.safetensors"
    print(f"[quantize] writing {out_path} ({len(cleaned)} tensors)...", flush=True)
    t0 = time.perf_counter()
    save_file(cleaned, str(out_path))
    size_gb = out_path.stat().st_size / 1e9
    elapsed = time.perf_counter() - t0
    print(f"[quantize] write: {elapsed:.1f} s ({size_gb:.2f} GiB)", flush=True)

    if scheme == "nf4":
        rule = (
            f"Linear modules with >={min_params:_} weight elements rewritten to "
            "bnb.nn.Linear4bit; smaller heads kept in compute_dtype (bfloat16)."
        )
        runtime_status = "loader-backed (install_prequantized_linears)"
        compute_dtype = "bfloat16"
    elif scheme == "int8":
        rule = (
            f"Linear modules with >={min_params:_} weight elements rewritten to "
            "bnb.nn.Linear8bitLt (has_fp16_weights=False, threshold=6.0); "
            "smaller heads kept in their original dtype. "
            "State dict carries weight (int8), SCB (fp32 per-row scale), "
            "weight_format (uint8 sentinel)."
        )
        runtime_status = (
            "upload-only — the pi05 adapter does NOT yet wire a fast-path "
            "for int8 packs. Do not point a manifest's weights_uri here "
            "without first adding install_prequantized_int8_linears in "
            "openral_sim._quantization and a sibling detect call in "
            "load_prequantized_state_for_rskill."
        )
        compute_dtype = "int8"
    else:  # pragma: no cover — guarded earlier
        raise NotImplementedError(scheme)

    meta = {
        "source_repo": metadata_source_repo or source_repo,
        "source_revision": metadata_source_revision or revision,
        "policy_class": policy_class_dotted,
        "quantization": {
            "scheme": scheme,
            "backend": "bitsandbytes",
            "compute_dtype": compute_dtype,
            "min_params_to_quantize": min_params,
            "rule": rule,
            "runtime_status": runtime_status,
        },
        "dropped_state_entries": dropped,
    }
    (out_dir / "quantization_metadata.json").write_text(json.dumps(meta, indent=2))


def _bnb_quantization_config(scheme: str) -> dict[str, Any]:
    """Return the ``transformers`` BitsAndBytesConfig block matching ``scheme``.

    Mirrors what ``openral_sim._quantization`` builds at runtime (nf4
    Linear4bit, bf16 compute + double-quant; or int8 Linear8bitLt, threshold
    6.0, fp16 weights disabled). Stamping it into config.json lets the Hub
    auto-tag the repo; without it the source's bf16 config.json is copied
    verbatim and mistagged (observed: the SO-101 nf4 repo tagged only
    "8-bit", no "nf4"/"4-bit").

    Args:
        scheme: ``"nf4"`` or ``"int8"``.

    Returns:
        A JSON-serialisable dict suitable as the value of ``config.json``'s
        ``quantization_config`` key.
    """
    if scheme == "nf4":
        return {
            "quant_method": "bitsandbytes",
            "load_in_4bit": True,
            "load_in_8bit": False,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "bfloat16",
            "bnb_4bit_use_double_quant": True,
        }
    if scheme == "int8":
        return {
            "quant_method": "bitsandbytes",
            "load_in_8bit": True,
            "load_in_4bit": False,
            "llm_int8_threshold": 6.0,
            "llm_int8_has_fp16_weight": False,
        }
    raise NotImplementedError(f"no BitsAndBytesConfig mapping for scheme {scheme!r}")


def _stamp_quantization_config(out_dir: Path, *, scheme: str, loader: str) -> None:
    """Inject a ``quantization_config`` into the staged ``config.json``.

    Writes the metadata the Hub uses to auto-tag the repo and that
    ``from_pretrained`` reads to rebuild the bnb config. No-op (logged) when
    no config.json is staged — lerobot checkpoints keep config elsewhere and
    use quantization_metadata.json instead.

    Gated to ``loader == "transformers"``: a lerobot config class (e.g.
    ``PI05Config``) raises ``DecodingError: fields quantization_config are
    not valid`` on the unknown field, and the lerobot runtime fast-path keys
    off quantization_metadata.json, not config.json.
    """
    if loader != "transformers":
        print(
            f"[quantize] loader={loader!r}: skipping quantization_config stamp "
            "(lerobot configs reject it; runtime reads quantization_metadata.json).",
            flush=True,
        )
        return
    config_path = out_dir / "config.json"
    if not config_path.exists():
        print(
            f"[quantize] no config.json in staging dir; skipping quantization_config stamp "
            f"(scheme={scheme}). The runtime overlay reads quantization_metadata.json instead.",
            flush=True,
        )
        return
    config = json.loads(config_path.read_text())
    if "quantization_config" in config:
        print(
            "[quantize] WARNING: source config.json already carries a quantization_config; "
            "overwriting with the freshly-applied scheme.",
            flush=True,
        )
    config["quantization_config"] = _bnb_quantization_config(scheme)
    config_path.write_text(json.dumps(config, indent=2))
    print(f"[quantize] stamped quantization_config (scheme={scheme}) into config.json", flush=True)


def _copy_source_config(source_repo: str, out_dir: Path, *, loader: str) -> None:
    """Pull the source's config / metadata / processor / custom-code sidecars.

    Copies ``*.json``, ``*.md``, ``policy_*_processor.safetensors`` (~10 KB
    each; lerobot's PreTrainedConfig hard-errors without the processor
    sidecars). For ``loader == "transformers"`` also copies every ``*.py`` —
    ``config.json``'s ``auto_map`` points at those modules and
    ``from_pretrained`` fails to import without them.

    Never copies the source weights (sharded ``model-XXXXX-of-YYYYY.safetensors``
    + index, or single-file ``model.safetensors``): would bloat the repo by
    ~20 GiB and shadow the nf4 pack this script just wrote (transformers
    prefers a sharded index over a single ``model.safetensors``).
    """
    print(f"[quantize] cloning {source_repo} architecture metadata...", flush=True)
    allow = ["*.json", "*.md", "*.safetensors", ".gitattributes"]
    if loader == "transformers":
        allow.append("*.py")
    if os.path.exists(source_repo):
        snapshot = Path(source_repo)
    else:
        snapshot = Path(
            snapshot_download(
                repo_id=source_repo,
                allow_patterns=allow,
                ignore_patterns=["model*.safetensors"],
            )
        )
    # Every copied file must live in the checkpoint: a planted symlink to, say,
    # ~/.ssh/id_ed25519 would otherwise land in the bundle and be uploaded. An HF
    # cache snapshot legitimately links into its sibling ``blobs`` dir.
    roots = [snapshot.resolve()]
    if snapshot.parent.name == "snapshots":
        roots.append((snapshot.parent.parent / "blobs").resolve())
    for src in snapshot.iterdir():
        if not src.is_file():
            continue
        # ignore_patterns only suppresses re-downloads; a prior snapshot_download
        # may have already pulled the full repo, so weight files can still be
        # symlinked here and would clobber/shadow the nf4 blob _save_state wrote.
        # Skip every source weight artefact explicitly.
        if src.name in {"model.safetensors", "model.safetensors.index.json"}:
            continue
        if src.name.startswith("model-") and src.suffix == ".safetensors":
            continue
        if src.suffix in {".json", ".md", ".safetensors", ".py"} or src.name == ".gitattributes":
            # Checked only on files that are copied: weight shards symlinked to other
            # storage are skipped above and never reach the bundle.
            target = src.resolve()
            if not any(target.is_relative_to(root) for root in roots):
                raise ValueError(
                    f"{src} links outside the checkpoint (to {target}); refusing to copy it "
                    "into the bundle."
                )
            shutil.copy(src, out_dir / src.name)


def _check_source_files(source: str, *, loader: str) -> None:
    """Refuse now what ``_upload`` would refuse after hours of work: a doubtful source file."""
    with tempfile.TemporaryDirectory() as tmp:
        _copy_source_config(source, Path(tmp), loader=loader)
        publishable_files(Path(tmp))


def _add_license_files(
    out_dir: Path, published: Callable[[str], bytes | None] = lambda name: None
) -> dict[str, bytes | None]:
    """Add the terms and notice the source's license requires, read from its model card.

    ``_copy_source_config`` put the card (``README.md``) in ``out_dir``. The upload is a
    modified copy of the weights, so the Gemma terms apply to it as well. Every pi0,
    pi0-FAST and pi0.5 checkpoint is built on Gemma and every OpenVLA one on Llama 2,
    whatever its card says. This adds terms; it does not lift a stricter license of the author.
    ``published`` reads what the target repo already has, which the upload would replace.
    Returns what ``out_dir`` had before under each name written, ``None`` for a new file.
    """
    card = out_dir / "README.md"
    declared = _parse_frontmatter(card.read_text(encoding="utf-8")) if card.exists() else {}
    license_id = str(declared.get("license") or "")
    config = out_dir / "config.json"
    policy = json.loads(config.read_text()) if config.exists() else {}
    family = str(policy.get("type") or policy.get("model_type") or "")  # lerobot, transformers
    real = {"pi0": "gemma", "pi0_fast": "gemma", "pi05": "gemma", "openvla": "llama2"}.get(
        family, license_id
    )
    if real != license_id:
        print(
            f"[quantize] WARNING: the source declares license {license_id or '(none)'!r}, but "
            f"{family} weights are {real!r}. Correct the target's card, unless the author "
            "states no license or a stricter one: then the target stays non-commercial.",
            flush=True,
        )
        license_id = real
    before: dict[str, bytes | None] = {}
    for name, content in license_files(license_id, out_dir, published).items():
        file = out_dir / name
        before[name] = file.read_bytes() if file.exists() else None
        file.write_bytes(content)
        print(f"[quantize] added {name} (license: {license_id})", flush=True)
    return before


def _auto_map_modules(out_dir: Path) -> set[str]:
    """Collect every ``trust_remote_code`` module file referenced by an ``auto_map``.

    The ``auto_map`` in ``config.json`` / ``processor_config.json`` /
    ``tokenizer_config.json`` points at ``"<module>.<ClassName>"`` (or a list /
    ``[slow, fast]`` tuple of them). Each ``<module>`` is a top-level ``*.py`` that
    MUST ship in the repo, or ``from_pretrained`` fails to import at load time.
    Returns the set of expected ``"<module>.py"`` filenames.
    """
    modules: set[str] = set()
    for cfg_name in ("config.json", "processor_config.json", "tokenizer_config.json"):
        cfg_path = out_dir / cfg_name
        if not cfg_path.is_file():
            continue
        try:
            auto_map = json.loads(cfg_path.read_text()).get("auto_map", {})
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(auto_map, dict):
            continue
        for target in auto_map.values():
            # A value is "module.ClassName" or a list/tuple of them (e.g. a
            # [slow, fast] processor pair); a ``None`` slot is skipped.
            for entry in target if isinstance(target, (list, tuple)) else [target]:
                if isinstance(entry, str) and "." in entry:
                    modules.add(entry.rsplit(".", 1)[0].split(".")[-1] + ".py")
    return modules


def _verify_auto_map_complete(out_dir: Path) -> None:
    """Fail loudly if an ``auto_map`` module is missing from the quantized bundle.

    Catches at quantize time rather than deploy time: a missing module makes
    ``from_pretrained`` raise ``"<repo> does not appear to have a file named
    <module>.py"`` — the bug that shipped
    ``rskill-molmoact2-franka_panda-libero_spatial`` without
    ``image_processing_molmoact2.py`` / ``video_processing_molmoact2.py``.
    """
    missing = sorted(m for m in _auto_map_modules(out_dir) if not (out_dir / m).is_file())
    if missing:
        raise RuntimeError(
            f"quantized bundle is missing trust_remote_code module(s) referenced by "
            f"auto_map: {missing}. These must ship or `from_pretrained` fails at load "
            f"time. _copy_source_config should have pulled every *.py from the source "
            f"(was the source loaded with --loader transformers?)."
        )


def _upload(out_dir: Path, target_repo: str, *, token: str, scheme: str) -> None:
    """Create the target repo (idempotent) and upload ``out_dir`` with its license files.

    They are chosen from what the repo has at the commit the upload builds on. When someone
    else pushed since, the Hub refuses the upload and they are chosen again; the weights are
    on the Hub by then and are not sent twice.
    """
    refuse_device_bound_artifacts(out_dir)
    uploaded, left_out, unsearched = publishable_files(out_dir)
    if note := left_out_note(left_out, unsearched):
        print(f"[quantize] {note}", flush=True)
    api = HfApi(token=token)
    print(f"[quantize] ensuring HF repo {target_repo} exists...", flush=True)
    api.create_repo(repo_id=target_repo, repo_type="model", exist_ok=True, private=False)

    def commit(parent: str | None) -> None:
        before = _add_license_files(
            out_dir, lambda name: published_file(api, target_repo, name, parent)
        )
        try:
            with only_these_files(out_dir, {*uploaded, *before}) as links:
                api.upload_folder(
                    folder_path=str(links),
                    repo_id=target_repo,
                    repo_type="model",
                    commit_message=f"add {scheme}-quantized weights (OpenRAL rSkill)",
                    parent_commit=parent,
                )
        except BaseException:  # Ctrl+C too: the pack stays, and must stay as it was
            for name, content in before.items():
                if content is None:
                    (out_dir / name).unlink(missing_ok=True)
                else:
                    (out_dir / name).write_bytes(content)
            raise

    print(f"[quantize] uploading {out_dir} -> {target_repo}...", flush=True)
    t0 = time.perf_counter()
    commit_on_head(api, target_repo, commit)
    print(f"[quantize] upload: {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def _save_and_upload(
    policy: torch.nn.Module, revision: str, args: argparse.Namespace, *, token: str | None
) -> int:
    """Write the quantized ``policy`` as a pack and publish it, unless ``args.skip_upload``.

    The pack stays on disk when the upload fails: quantizing again can take hours.
    """
    out_dir = Path(tempfile.mkdtemp(prefix="openral-rskill-quant-"))
    keep = args.keep_temp or args.skip_upload
    try:
        # The lerobot loader pins the dotted policy class so the runtime
        # adapter knows how to rebuild the graph; the transformers loader has
        # no such class, so record the loader sentinel instead.
        policy_class_dotted = (
            args.policy_class
            if args.loader == "lerobot"
            else f"transformers:{args.transformers_auto_class}"
        )
        _save_state(
            policy,
            out_dir,
            source_repo=args.source,
            revision=revision,
            policy_class_dotted=policy_class_dotted,
            scheme=args.scheme,
            min_params=args.min_params,
            metadata_source_repo=args.metadata_source_repo,
            metadata_source_revision=args.metadata_source_revision,
        )
        _copy_source_config(args.source, out_dir, loader=args.loader)
        # Stamp the bnb quantization_config so the Hub auto-tags the mirror
        # (bitsandbytes / nf4 / 4-bit). Must run AFTER _copy_source_config,
        # which brings the source's bf16 config.json into the staging dir.
        # Gated to the transformers loader inside the function (lerobot configs
        # reject the field — see _stamp_quantization_config).
        _stamp_quantization_config(out_dir, scheme=args.scheme, loader=args.loader)
        # Fail before publishing a repo whose auto_map references a
        # trust_remote_code module that did not make it into the bundle (the
        # molmoact2-libero-nf4 image/video_processing.py regression).
        _verify_auto_map_complete(out_dir)
        if args.skip_upload:
            _add_license_files(out_dir)
            print(f"[quantize] --skip-upload; bundle left at {out_dir}", flush=True)
            return 0
        assert token  # narrowed above
        keep = True  # an upload that fails must not cost the quantized weights
        _upload(out_dir, args.target, token=token, scheme=args.scheme)
        keep = args.keep_temp
        print(f"[quantize] done. Repo: https://huggingface.co/{args.target}")
        return 0
    finally:
        if keep:
            print(f"[quantize] staging dir kept: {out_dir}", flush=True)
        else:
            shutil.rmtree(out_dir, ignore_errors=True)


def main() -> int:
    """CLI entry point. See module docstring for usage."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source",
        default="outputs/run_artifacts/r365_pi05_ckpt_lerobot",
        help="Source HF Hub repo (must be loadable by the policy class).",
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Target HF Hub repo for the quantized artefact.",
    )
    parser.add_argument(
        "--policy-class",
        default="lerobot.policies.pi05.modeling_pi05.PI05Policy",
        help=(
            "Fully qualified dotted path to the lerobot policy class "
            "(loader=lerobot only). "
            "Examples: lerobot.policies.pi05.modeling_pi05.PI05Policy, "
            "lerobot.policies.smolvla.modeling_smolvla.SmolVLAPolicy."
        ),
    )
    parser.add_argument(
        "--loader",
        default="lerobot",
        choices=["lerobot", "transformers"],
        help=(
            "How to load the source checkpoint. 'lerobot' (default) uses "
            "--policy-class.from_pretrained; 'transformers' uses "
            "AutoModelForImageTextToText for custom-code action-reasoning "
            "models (e.g. allenai/MolmoAct2-LIBERO). The quantize / save / "
            "upload steps are loader-agnostic."
        ),
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help=(
            "Forwarded to the transformers loader (loader=transformers). "
            "Required for custom_code models such as MolmoAct2. "
            "SECURITY: this EXECUTES code shipped in the source repo (RCE). "
            f"Only the {sorted(_DEFAULT_TRUSTED_REMOTE_CODE_ORGS)} org(s) are trusted by "
            f"default; add others via {_TRUSTED_ORGS_ENV} (comma-separated) or set "
            f"{_ALLOW_REMOTE_CODE_ENV}=1 to acknowledge an untrusted repo for one run."
        ),
    )
    parser.add_argument(
        "--transformers-auto-class",
        default="AutoModelForImageTextToText",
        choices=["AutoModel", "AutoModelForImageTextToText"],
        help=(
            "Transformers auto class used when --loader=transformers. "
            "MolmoAct2-style repos use AutoModelForImageTextToText; "
            "LocateAnything registers its custom code under AutoModel."
        ),
    )
    parser.add_argument(
        "--scheme",
        default="nf4",
        choices=["nf4", "int8"],
        help=(
            "Quantization scheme to apply. 'nf4' is loader-backed; "
            "'int8' is upload-only (no runtime fast-path yet)."
        ),
    )
    parser.add_argument(
        "--min-params",
        type=int,
        default=4_000_000,
        help=(
            "Minimum Linear weight elements to quantize. Smaller heads stay in "
            "compute dtype. Defaults to 4M (PaliGemma / SmolVLA paper threshold)."
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device for the bnb pack (must be CUDA for nf4).",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Leave the staging directory intact after upload (debug).",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Only quantize + save locally; do not touch the Hub.",
    )
    parser.add_argument(
        "--metadata-source-repo",
        default=None,
        help=(
            "Public upstream repo/path to record in quantization_metadata.json. "
            "Use when --source is a local converted checkpoint derived from a "
            "separate canonical source."
        ),
    )
    parser.add_argument(
        "--metadata-source-revision",
        default=None,
        help=(
            "Public upstream revision to record in quantization_metadata.json. "
            "Use with --metadata-source-repo for local converted checkpoints."
        ),
    )
    args = parser.parse_args()
    # ADR-0123: every scheme this tool writes (nf4, int8) is sub-16-bit.
    from openral_rskill.quantization_gate import require_pro_for_dtype

    require_pro_for_dtype(args.scheme, what="tools/quantize_rskill.py")

    # Resolve a write token from env first, then from the cached
    # `huggingface-cli login` credential (`~/.cache/huggingface/token`).
    # Letting the cached login work means contributors don't need to
    # re-export HF_TOKEN every shell session just to push a new rSkill.
    token = os.environ.get("HF_TOKEN") or get_token()
    if not args.skip_upload and not token:
        print(
            "ERROR: no HF token found; export HF_TOKEN=<write-token> or "
            "run `huggingface-cli login` before uploading.",
            file=sys.stderr,
        )
        return 1

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("ERROR: --device=cuda but no CUDA device available.", file=sys.stderr)
        return 1

    # The transformers loader ignores --policy-class; only resolve the dotted
    # path when we're actually going to call it.
    policy_class: type | None = None
    if args.loader == "lerobot":
        try:
            policy_class = _resolve_policy_class(args.policy_class)
        except (ImportError, AttributeError, ValueError) as exc:
            print(
                f"ERROR: could not resolve --policy-class={args.policy_class!r}: {exc}",
                file=sys.stderr,
            )
            return 1

    if not args.skip_upload:
        try:
            _check_source_files(args.source, loader=args.loader)
        except (ROSConfigError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    policy, revision = _build_policy_and_quantize(
        args.source,
        device=args.device,
        policy_class=policy_class,
        loader=args.loader,
        trust_remote_code=args.trust_remote_code,
        transformers_auto_class=args.transformers_auto_class,
        scheme=args.scheme,
        min_params=args.min_params,
    )

    return _save_and_upload(policy, revision, args, token=token)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
