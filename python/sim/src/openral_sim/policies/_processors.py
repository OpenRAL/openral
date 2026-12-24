"""Manifest-first per-file resolver for policy processor JSON sidecars.

Used by ``openral_sim.policies.diffusion``, ``openral_sim.policies.xvla`` and
``openral_sim.policies.pi05`` for the ``policy_preprocessor.json`` /
``policy_postprocessor.json`` sidecars that lerobot's ``make_pre_post_processors`` /
``PolicyProcessorPipeline.from_pretrained`` consume. Prefers per-file download via
``RSkillManifest.processors``; falls back to ``snapshot_download`` for explicit-scheme URIs (e.g.
``hf://lerobot/diffusion_pusht``) that predate that contract.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from openral_core.exceptions import ROSConfigError
from openral_rskill._vla_core import materialize_processor_dir

if TYPE_CHECKING:
    from openral_core import VLASpec

__all__ = ["require_norm_stats", "resolve_processor_dir"]


def resolve_processor_dir(spec: VLASpec | Any, repo_id: str, *, revision: str | None = None) -> str:
    """Return a local directory containing the processor JSON sidecars.

    Resolution order:

    1. If ``spec.weights_uri`` is a bare rSkill reference (no explicit
       scheme) **and** the resolved manifest declares a ``processors``
       block, call
       ``materialize_processor_dir`` —
       per-file ``hf_hub_download`` of exactly the two URIs
       (``preprocessor_uri`` / ``postprocessor_uri``).
    2. Otherwise fall back to ``snapshot_download(repo_id)``. This path
       is what explicit-scheme URIs (e.g. ``hf://lerobot/diffusion_pusht``,
       which predates the per-file processor contract) still rely on.

    Args:
        spec: A sim-layer ``VLASpec`` (or duck-typed equivalent with a
            ``weights_uri`` attribute).
        repo_id: The Hugging Face Hub repo id resolved from
            ``spec.weights_uri`` — used by the snapshot fallback.
        revision: The commit ``repo_id``'s weights load at. The fallback uses it too:
            normalisation stats from another commit would silently rescale actions.

    Returns:
        Absolute path to a directory containing
        ``policy_preprocessor.json`` and ``policy_postprocessor.json``
        either symlinked in by the manifest-first path or downloaded by
        the snapshot fallback.
    """
    weights_uri = str(getattr(spec, "weights_uri", "") or "")
    if not weights_uri.startswith(("hf://", "local://", "file://", "http://", "https://")):
        from openral_rskill.loader import load_rskill_manifest

        manifest = load_rskill_manifest(weights_uri)
        if manifest.processors is not None:
            return materialize_processor_dir(manifest)

    from openral_rskill import local_snapshot_dir

    # Directory-aware: an installed rSkill snapshot resolves to itself.
    return local_snapshot_dir(repo_id, revision=revision)


def require_norm_stats(
    policy_config: Any, *, adapter: str, source: str, action: bool, state: bool
) -> None:
    """Refuse a policy whose action or state normalisation has no statistics to apply.

    A policy trained on normalised data emits actions in that space (``[-1, 1]`` or unit
    variance). Without the statistics those numbers would reach the robot as joint targets,
    inside its joint limits, so no later check would stop them.

    Args:
        policy_config: The lerobot policy config; ``normalization_mapping`` says which
            feature types were normalised, ``input_features`` whether a state is read.
        adapter: Adapter name for the message.
        source: The checkpoint the statistics were looked for in.
        action: Whether action statistics were found.
        state: Whether state statistics were found.

    Raises:
        ROSConfigError: A normalised feature type has no statistics. ``IDENTITY`` needs none.

    Example:
        >>> from types import SimpleNamespace
        >>> cfg = SimpleNamespace(normalization_mapping={"ACTION": "IDENTITY"}, input_features={})
        >>> require_norm_stats(cfg, adapter="ACT", source="x", action=False, state=False)
    """

    def _label(value: Any) -> str:
        return str(getattr(value, "value", value))

    # A feature type absent from the mapping counts as normalised: unknown is refused.
    modes = {_label(k): _label(v) for k, v in policy_config.normalization_mapping.items()}
    reads_state = any(_label(f.type) == "STATE" for f in policy_config.input_features.values())
    missing = [
        kind
        for kind, needed, found in (("ACTION", True, action), ("STATE", reads_state, state))
        if needed and not found and modes.get(kind) != "IDENTITY"
    ]
    if missing:
        raise ROSConfigError(
            f"{adapter}: {source} was trained with normalised {' and '.join(missing)} "
            f"({', '.join(f'{k}={modes.get(k)}' for k in missing)}) but model.safetensors holds no "
            "statistics for it; running it would send normalised values to the robot. Declare the "
            "checkpoint's policy_preprocessor.json and policy_postprocessor.json in the rSkill "
            "manifest's `processors` block."
        )
