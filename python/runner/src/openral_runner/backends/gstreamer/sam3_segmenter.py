"""SAM 3 promptable point / box segmenter, on the process's shared SAM 3.

The SAM 3 counterpart of ``Sam2Segmenter``, selected for ``kind: segmenter``
manifests whose ``segmenter.engine`` is ``sam3_hf``
(``rskills/sam3-grasped-object-mask``). It answers the same geometric question —
"which pixels belong to the thing under this point / in this box?" — with
``Sam3TrackerModel`` (SAM 3's SAM 2-style promptable head), and has the same
public surface: ``segment`` with identical prompt validation and area-ascending
``MaskCandidate`` s (never ordered or filtered by score), ``warm_up``, ``close``.

Why it exists: on one GPU a robot stack ran a SAM 3 locator, a SAM 3 continuous
detector and a SAM 2.1 segmenter, three CUDA contexts and three copies of
weights beside its policy, and OOMed. This backend takes its model from
``acquire_sam3(..., tracker=True)``: the tracker's ``vision_encoder.backbone``
is the locator's own, so a segmenter hosted in the locator's process adds ~25 MB,
not another model. Its forward passes hold ``SAM3_FORWARD_LOCK`` like the
locator's, and ``close`` only drops its reference — a segmenter deactivated
between skills never frees the backbone the locator still serves from.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from openral_runner.backends.gstreamer.sam2_segmenter import Sam2Segmenter
from openral_runner.backends.gstreamer.sam3_shared import (
    SAM3_FORWARD_LOCK,
    SharedSam3,
    acquire_sam3,
    release_sam3,
)

if TYPE_CHECKING:  # pragma: no cover — typing only
    from PIL.Image import Image as PILImage

__all__ = ["Sam3PointSegmenter"]


class Sam3PointSegmenter(Sam2Segmenter):
    """Point / box prompted SAM 3 segmenter (``Sam3TrackerModel``) on the shared SAM 3.

    Same constructor arguments and ``segment`` contract as ``Sam2Segmenter``;
    only the model, its load (``acquire_sam3(..., tracker=True)``) and its
    forward pass differ: float inputs are cast to the shared compute dtype (bf16
    on CUDA), the pass holds ``SAM3_FORWARD_LOCK``, and the CUDA cache is handed
    back afterwards, as ``Sam3Detector`` does.

    Example:
        >>> seg = Sam3PointSegmenter(model_id="m", weights_source="facebook/sam3")
        >>> seg.kind, seg.model_id
        ('segmenter', 'm')
    """

    _shared: SharedSam3 | None = None
    _dtype: Any = None

    def _ensure_ready(self) -> None:
        """Take a reference on the shared SAM 3 with its tracker head, on first use."""
        if self._model is not None:
            return
        self._shared = acquire_sam3(self._weights_source, self._device_pref, tracker=True)
        self._torch = self._shared.torch
        self._device = self._shared.device
        self._dtype = self._shared.dtype
        self._processor = self._shared.tracker_processor
        self._model = self._shared.tracker_model

    def _predict(self, image: PILImage, prompts: dict[str, Any]) -> tuple[Any, Any]:
        """One tracker pass under ``SAM3_FORWARD_LOCK``: ``(masks, iou_scores)``."""
        inputs = self._processor(images=image, return_tensors="pt", **prompts).to(self._device)
        # Only the image goes to the compute dtype. Prompt points and boxes are pixel
        # coordinates: bf16 steps by 4 px near 1000, enough to move a point onto the
        # neighbouring object. The prompt encoder casts them itself, after normalising.
        model_inputs = {
            k: (v.to(self._dtype) if k == "pixel_values" else v)
            for k, v in inputs.items()
            if k != "original_sizes"
        }
        with SAM3_FORWARD_LOCK, self._torch.inference_mode():
            outputs = self._model(**model_inputs, multimask_output=self._multimask)
            masks = self._processor.post_process_masks(
                outputs.pred_masks.float(), inputs["original_sizes"]
            )[0]
            scores = outputs.iou_scores.float()
            if self._device.startswith("cuda"):
                # Hand the activation cache back to a co-resident policy.
                self._torch.cuda.empty_cache()
        return masks, scores

    def close(self) -> None:
        """Drop this segmenter's reference on the shared SAM 3 (the last one frees VRAM)."""
        shared, self._shared = self._shared, None
        self._model = None
        self._processor = None
        if shared is not None:
            release_sam3(shared)
