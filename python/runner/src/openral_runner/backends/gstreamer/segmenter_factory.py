"""Manifest → segmenter-backend dispatch for ``kind: segmenter`` rSkills.

The sibling of ``detector_factory``, and
GStreamer-free for the same reason: the manifest↔backend selection stays
unit-testable without a live pipeline or a model load.

Dispatch keys on the manifest's ``segmenter.engine``, which is REQUIRED — there
is no legacy ``runtime``-keyed fallback to preserve for this kind, so unlike
``build_manifest_detector``
this never has to guess:

* ``engine: sam2_hf`` → the in-process Transformers promptable segmenter
  (``Sam2Segmenter``). No ``onnx_path``; the model loads
  under the runtime's own ``transformers``.
* ``engine: sam3_hf`` → the SAM 3 point / box segmenter (``Sam3PointSegmenter``)
  on the process's shared SAM 3, so a SAM 3 locator in the same process shares
  its weights.
"""

from __future__ import annotations

from openral_core.exceptions import ROSConfigError
from openral_core.schemas import RSkillManifest, SegmenterEngine
from openral_rskill.loader import check_deployment_license
from openral_rskill.quantization_gate import require_pro_for_manifest

from openral_runner.backends.gstreamer.detector_factory import weights_source_from_manifest
from openral_runner.backends.gstreamer.sam2_segmenter import Sam2Segmenter
from openral_runner.backends.gstreamer.sam3_segmenter import Sam3PointSegmenter

__all__ = ["build_manifest_segmenter"]


def build_manifest_segmenter(manifest: RSkillManifest, *, device: str = "auto") -> Sam2Segmenter:
    """Build the segmenter backend for a ``kind: segmenter`` manifest.

    Args:
        manifest: A validated manifest with ``kind == "segmenter"``.
        device: Torch device preference. ``"auto"`` picks CUDA when available,
            else CPU. An explicit ``"cpu"`` is the honest setting on a
            pre-sm_70 dev GPU, where the CUDA wheels ship no kernels for the
            card and ``torch.cuda.is_available()`` alone would mislead the
            auto path. Not a manifest field — the same weights run on either
            device, so this is host posture rather than skill contract.

    Returns:
        The backend instance, which exposes
        ``segment(frame_bgr, width, height, *, positive_points, negative_points, box_xyxy)``
        and must be ``warm_up``-ed at node
        activate.

    Raises:
        ROSConfigError: If the manifest is not a ``kind: segmenter`` with a
            ``segmenter`` block, names an engine with no backend, or a commercial
            deployment may not load the weights' license.

    Example:
        >>> from openral_core import RSkillManifest
        >>> from pathlib import Path
        >>> import yaml
        >>> path = Path("rskills/rskill-sam2_1-any-grasped_object_mask/rskill.yaml")
        >>> m = RSkillManifest.model_validate(yaml.safe_load(path.read_text()))
        >>> build_manifest_segmenter(m).model_id
        'OpenRAL/rskill-sam2_1-any-grasped_object_mask'
    """
    if manifest.kind != "segmenter" or manifest.segmenter is None:
        raise ROSConfigError(
            f"build_manifest_segmenter: manifest {manifest.name!r} is not a "
            f"kind:segmenter with a segmenter block (kind={manifest.kind!r})."
        )
    check_deployment_license(manifest)
    dtype = require_pro_for_manifest(manifest)
    contract = manifest.segmenter
    backends: dict[SegmenterEngine, type[Sam2Segmenter]] = {
        SegmenterEngine.SAM2_HF: Sam2Segmenter,
        SegmenterEngine.SAM3_HF: Sam3PointSegmenter,
    }
    backend = backends.get(contract.engine)
    if backend is None:  # pragma: no cover — every SegmenterEngine has a backend today
        raise ROSConfigError(
            f"build_manifest_segmenter: manifest {manifest.name!r} names engine "
            f"{contract.engine.value!r}, which has no backend."
        )
    # `weights_source_from_manifest` is shared with the detector factory rather
    # than reimplemented (CLAUDE.md §1.13): it applies the same `hf://` stripping
    # and the same immutable-revision requirement for `trust_remote_code`
    # checkpoints. Its `source_repo` fallback is unreachable here — the schema
    # makes `weights_uri` REQUIRED for `kind: segmenter`.
    return backend(
        model_id=manifest.name,
        weights_source=weights_source_from_manifest(manifest, dtype),
        max_prompt_points=contract.max_prompt_points,
        multimask=contract.multimask,
        min_mask_area_px=contract.min_mask_area_px,
        device=device,
    )
