"""Manifest → detector-backend dispatch for ``kind: detector`` rSkills.

A GStreamer-free seam (no ``gi`` import) so the runtime↔backend selection is
unit-testable without a live pipeline. ``DetectorRunner``
delegates construction here.

Dispatch keys on the manifest's ``detector.engine`` first (when set), then
falls back to the legacy ``runtime``-based selection:

* ``engine: zeroshot_hf`` → the in-process Transformers open-vocabulary detector
  (``OmDetTurboDetector``,
  ``ZEROSHOT_HF``) run over a fixed
  vocabulary. No ``onnx_path``; the model loads under the runtime's own
  ``transformers``.
* ``engine: sam3_hf`` → the in-process Meta SAM 3 text-prompted locator
  (``Sam3Detector``, ``SAM3_HF``), one forward pass per query label.
* ``runtime: onnx`` / ``tensorrt`` (or ``engine: rtdetr_onnx``) → an ONNX-backed
  detector (``ObjectsDetector`` CPU tier or
  ``NvmmObjectsDetector`` NVMM tier), built from the
  caller-resolved ``onnx_path``.
* ``engine: ovb_sidecar`` → the out-of-process Open Vision Banana referring-
  segmentation locator (``OpenVisionBananaDetector``, ``OVB_SIDECAR``); its
  base pipeline and transformer subfolder come from ``DetectorContract.ovb``.
* ``runtime: pytorch`` (or ``engine: vlm_sidecar``) → the out-of-process
  open-vocabulary VLM detector
  (``LocateAnythingDetector``,
  ``VLM_SIDECAR``). No ``onnx_path`` is
  needed; the model runs in an isolated sidecar.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openral_core.exceptions import ROSConfigError
from openral_core.schemas import (
    DetectorEngine,
    DetectorMode,
    QuantizationDtype,
    RSkillManifest,
    RSkillRuntime,
)
from openral_rskill.loader import check_deployment_license
from openral_rskill.quantization_gate import (
    pro_quantization_installed,
    require_pro_for_manifest,
    sidecar_token_for_dtype,
)

from openral_runner.backends.gstreamer.objects_detector import (
    DetectorTier,
    make_objects_detector,
    select_detector_tier,
)

__all__ = [
    "DetectorNodeWiring",
    "build_manifest_detector",
    "detector_node_wiring",
    "weights_source_from_manifest",
]


@dataclass(frozen=True)
class DetectorNodeWiring:
    """How the perception detector node wires a detector, given its mode.

    A GStreamer/rclpy-free policy object so the node's wiring decision is
    unit-testable without ROS; ``RosImageObjectDetectorNode`` consumes it.

    Attributes:
        run_continuous_leg: The primary camera runs the continuous detect+publish
            leg (streams ``ObjectsMetadata`` into world state). ``True`` for
            ``continuous`` background producers.
        serve_on_demand: Expose the read-only ``locate_in_view`` service and
            subscribe the ``detector_query`` retarget topic. ``True`` for
            ``on_demand`` prompted locators.
    """

    run_continuous_leg: bool
    serve_on_demand: bool


def detector_node_wiring(mode: DetectorMode, *, continuous_leg: str = "auto") -> DetectorNodeWiring:
    """Map a detector's invocation mode to its node wiring.

    The two modes are mutually exclusive at the node:

    * ``continuous`` → a background producer: run the publish leg, do **not**
      serve queries (no ``locate_in_view`` service, no ``detector_query`` topic).
    * ``on_demand`` → a prompted locator: serve queries, do **not** publish
      continuously (frames are still cached so the service can answer about the
      current view).

    ``continuous_leg="on"`` also runs the publish leg on an ``on_demand`` locator, so
    one loaded model serves both jobs (the SAM 3 locator standing in for the SAM 3
    continuous detector, ``deploy_e2e``): the leg detects the persistent vocabulary
    (``detect``), while ``locate_in_view`` keeps its one-shot ``detect_with_query``.

    Args:
        mode: The manifest's ``DetectorContract.mode``.
        continuous_leg: ``"auto"`` (the mode decides) or ``"on"``.

    Returns:
        The ``DetectorNodeWiring`` policy for ``mode``.

    Raises:
        ROSConfigError: If ``continuous_leg`` is neither ``"auto"`` nor ``"on"``.

    Example:
        >>> detector_node_wiring(DetectorMode.CONTINUOUS).run_continuous_leg
        True
        >>> detector_node_wiring(DetectorMode.ON_DEMAND).serve_on_demand
        True
        >>> detector_node_wiring(DetectorMode.ON_DEMAND, continuous_leg="on")
        DetectorNodeWiring(run_continuous_leg=True, serve_on_demand=True)
    """
    if continuous_leg not in ("auto", "on"):
        raise ROSConfigError(f"continuous_leg must be 'auto' or 'on', got {continuous_leg!r}")
    if mode is DetectorMode.ON_DEMAND:
        return DetectorNodeWiring(run_continuous_leg=continuous_leg == "on", serve_on_demand=True)
    return DetectorNodeWiring(run_continuous_leg=True, serve_on_demand=False)


def weights_source_from_manifest(
    manifest: RSkillManifest, dtype: QuantizationDtype | None = None
) -> str:
    """Resolve the HF repo the model backend should load.

    Used by the VLM-sidecar (``LocateAnythingDetector``) and the in-process
    (``OmDetTurboDetector``, ``Sam3Detector``) backends. Prefers
    ``manifest.weights_uri_for(dtype)`` — the weights the rSkill ships for the dtype
    being loaded: the upstream checkpoint at the default dtype, and for an int4
    variant with its own pack, that self-describing prequantized pack (loaded
    directly, ~2.3 GB, no on-the-fly quantize). ``dtype=None`` means the manifest's
    runtime dtype (``pro_default`` under OpenRAL Pro, ADR-0139), the one
    ``require_pro_for_manifest`` returns. Falls back to ``source_repo`` (upstream
    provenance) when that URI is absent or not an ``hf://`` URI (e.g. a ``local://``
    ONNX path). Strips only the ``hf://`` scheme; immutable ``@revision`` suffixes
    are preserved for the sidecar.
    """
    if dtype is None:
        dtype = manifest.quantization.runtime_dtype(pro_installed=pro_quantization_installed())
    weights_uri = manifest.weights_uri_for(dtype)
    hf_weights = weights_uri if weights_uri and weights_uri.startswith("hf://") else None
    raw = hf_weights or manifest.source_repo or "nvidia/LocateAnything-3B"
    source = raw.removeprefix("hf://")
    trust_remote_code = bool(
        manifest.quantization is not None
        and manifest.quantization.extra.get("trust_remote_code") is True
    )
    if trust_remote_code and "@" not in source:
        raise ROSConfigError(
            f"detector {manifest.name!r} executes checkpoint-supplied code; "
            "weights_uri must pin an immutable '@<sha>' revision."
        )
    return source


def build_manifest_detector(
    manifest: RSkillManifest,
    *,
    onnx_path: str | Path | None = None,
    tier: DetectorTier | None = None,
) -> tuple[Any, DetectorTier]:
    """Build the detector backend for a ``kind: detector`` manifest.

    Args:
        manifest: A validated manifest with ``kind == "detector"``.
        onnx_path: Caller-resolved ONNX weights path. Required for ``onnx`` /
            ``tensorrt`` runtimes; ignored for ``pytorch`` (VLM sidecar).
        tier: Explicit ONNX-tier override; ``None`` auto-selects. Ignored for
            the ``pytorch`` runtime.

    Returns:
        ``(detector, tier)`` — the backend instance and its resolved tier. The
        backend exposes ``detect(frame_bgr, width, height, sensor_id)``.

    Raises:
        ROSConfigError: If the manifest is not a detector, an ONNX runtime is
            requested without an ``onnx_path``, or a commercial deployment may not
            load the weights' license.
    """
    if manifest.kind != "detector" or manifest.detector is None:
        raise ROSConfigError(
            f"build_manifest_detector: manifest {manifest.name!r} is not a "
            f"kind:detector with a detector block (kind={manifest.kind!r})."
        )
    check_deployment_license(manifest)
    contract = manifest.detector
    # ADR-0123/0139: the runtime dtype (pro_default under Pro); sub-16-bit needs Pro.
    dtype = require_pro_for_manifest(manifest)

    # Explicit engine selector wins (disambiguates backends that share a
    # runtime: an in-process zero-shot detector is `runtime: pytorch` too).
    if contract.engine is DetectorEngine.ZEROSHOT_HF:
        # Lazy import: keeps torch/transformers off the path for ONNX-only runners.
        from openral_runner.backends.gstreamer.omdet_turbo_detector import (  # noqa: PLC0415
            OmDetTurboDetector,
        )

        zs = OmDetTurboDetector(
            labels=contract.labels,
            model_id=manifest.name,
            weights_source=weights_source_from_manifest(manifest, dtype),
            score_threshold=contract.score_threshold,
        )
        return zs, DetectorTier.ZEROSHOT_HF

    if contract.engine is DetectorEngine.SAM3_HF:
        # Lazy import: keeps torch/transformers off the path for ONNX-only runners.
        from openral_runner.backends.gstreamer.sam3_detector import (  # noqa: PLC0415
            Sam3Detector,
        )

        sam3 = Sam3Detector(
            labels=contract.labels,
            model_id=manifest.name,
            weights_source=weights_source_from_manifest(manifest, dtype),
            score_threshold=contract.score_threshold,
        )
        return sam3, DetectorTier.SAM3_HF

    if contract.engine is DetectorEngine.OVB_SIDECAR:
        # Lazy import: keeps zmq/numpy/PIL off the path for ONNX-only runners.
        from openral_runner.backends.gstreamer.ovb_detector import (  # noqa: PLC0415
            OpenVisionBananaDetector,
        )

        ovb = contract.ovb
        assert ovb is not None  # DetectorContract._check_ovb_block guarantees it
        ovb_kwargs: dict[str, Any] = {}
        if contract.max_side is not None:
            ovb_kwargs["max_side"] = contract.max_side
        ovb_detector = OpenVisionBananaDetector(
            labels=contract.labels,
            model_id=manifest.name,
            weights_source=weights_source_from_manifest(manifest, dtype),
            base_pipeline=ovb.base_pipeline_uri.removeprefix("hf://"),
            transformer_subfolder=ovb.transformer_subfolder,
            num_inference_steps=ovb.num_inference_steps,
            guidance_scale=ovb.guidance_scale,
            seed=ovb.seed,
            **ovb_kwargs,
        )
        return ovb_detector, DetectorTier.OVB_SIDECAR

    if manifest.runtime is RSkillRuntime.PYTORCH:
        # Lazy import: keeps zmq/numpy/PIL off the path for ONNX-only runners.
        from openral_runner.backends.gstreamer.locateanything_detector import (  # noqa: PLC0415
            LocateAnythingDetector,
        )

        vlm_kwargs: dict[str, Any] = {
            "labels": contract.labels,
            "model_id": manifest.name,
            "weights_source": weights_source_from_manifest(manifest, dtype),
            "quantization": sidecar_token_for_dtype(dtype, what=f"rSkill {manifest.name!r}"),
        }
        if contract.max_side is not None:
            vlm_kwargs["max_side"] = contract.max_side
        vlm = LocateAnythingDetector(**vlm_kwargs)
        return vlm, DetectorTier.VLM_SIDECAR

    if onnx_path is None:
        raise ROSConfigError(
            f"build_manifest_detector: runtime {manifest.runtime.value!r} for "
            f"{manifest.name!r} needs a resolved onnx_path."
        )
    # DetectorContract.input_size is (width, height); the ONNX detector classes
    # take (net_h, net_w).
    net_w, net_h = contract.input_size
    resolved_tier = tier if tier is not None else select_detector_tier()
    onnx_detector = make_objects_detector(
        onnx_path,
        labels=contract.labels,
        model_id=manifest.name,
        tier=resolved_tier,
        input_size=(net_h, net_w),
        score_threshold=contract.score_threshold,
    )
    return onnx_detector, resolved_tier
