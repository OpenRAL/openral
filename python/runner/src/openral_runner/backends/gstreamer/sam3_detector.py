"""In-process open-vocabulary locator backed by Meta's SAM 3 (``facebook/sam3``).

SAM 3 is a first-class ``transformers`` architecture (``Sam3Model`` +
``Sam3Processor``) that loads under the runtime's own ``transformers>=5``, so
like OmDet-Turbo it runs **in process** — no sidecar, no ZMQ — selected as
``DetectorTier.SAM3_HF`` for manifests whose ``detector.engine`` is
``sam3_hf`` (``rskills/sam3-locator``).

SAM 3 takes one text concept per forward pass and returns every instance of
it, each with its own score. The backend runs one pass per label in the query
and names each instance with the label it was prompted with, so the output has
the same shape as ``OmDetTurboDetector``'s: one ``ObjectDetection2D`` per
instance, labelled with one class of the query. Scores are per-concept (no
softmax across the query's classes), so a box is never pulled towards a
neighbouring label the way OmDet's are. Each instance mask is reduced to its
outline (``ObjectDetection2D.contour``, at most 64 pixel points, via
``mask_contour``) so the console can draw the segment, not just the box.

Same public interface as ``OmDetTurboDetector`` (``detect`` /
``detect_with_query`` / ``set_query`` / ``close``); queries are parsed by the
same ``query_to_classes``. ``torch`` / ``transformers`` are imported lazily at
first ``detect()`` so this module imports cleanly on hosts without the wheels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog
from openral_core import ObjectsMetadata
from openral_core.exceptions import ROSConfigError
from openral_rskill.quantization_gate import require_pro_for_checkpoint

from openral_runner.backends.gstreamer.omdet_turbo_detector import (
    build_objects_metadata_from_results,
    query_to_classes,
)
from openral_runner.backends.gstreamer.sam3_shared import (
    SAM3_FORWARD_LOCK,
    SharedSam3,
    acquire_sam3,
    release_sam3,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

__all__ = ["Sam3Detector", "mask_contour"]

log = structlog.get_logger(__name__)

# Pixel threshold on SAM 3's per-instance mask logits (post-processor default).
_MASK_THRESHOLD = 0.5
# ObjectDetection2D.contour's cap; approxPolyDP coarsens until the outline fits.
_MAX_CONTOUR_POINTS = 64
_MIN_POLYGON_POINTS = 3


def mask_contour(mask: NDArray[np.bool_]) -> list[tuple[float, float]] | None:
    """The outline of a binary instance mask as at most 64 ``(x, y)`` pixel points.

    Largest external contour (``cv2.findContours``), simplified with
    ``cv2.approxPolyDP`` at 1% of its perimeter and coarsened further until it
    fits ``_MAX_CONTOUR_POINTS``. ``None`` for an empty or degenerate mask.

    Example:
        >>> import numpy as np
        >>> m = np.zeros((40, 60), dtype=bool)
        >>> m[10:30, 20:50] = True
        >>> sorted(mask_contour(m))
        [(20.0, 10.0), (20.0, 29.0), (49.0, 10.0), (49.0, 29.0)]
    """
    import cv2  # noqa: PLC0415 — lazy: opencv ships via lerobot in the default sync
    import numpy as np  # noqa: PLC0415

    found, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not found:
        return None
    outline = max(found, key=cv2.contourArea)
    eps = 0.01 * cv2.arcLength(outline, True)
    poly = cv2.approxPolyDP(outline, eps, True)
    while len(poly) > _MAX_CONTOUR_POINTS:
        eps *= 1.5
        poly = cv2.approxPolyDP(outline, eps, True)
    if len(poly) < _MIN_POLYGON_POINTS:
        return None
    return [(float(x), float(y)) for x, y in poly.reshape(-1, 2)]


class Sam3Detector:
    """In-process SAM 3 text-prompted locator, one forward pass per label.

    Loads ``Sam3Processor`` + ``Sam3Model`` from ``weights_source`` on first
    ``detect``: bf16 on CUDA (when available), fp32 on CPU, through the
    process-wide ``acquire_sam3`` cache, so a ``Sam3PointSegmenter`` in the same
    process reuses the same weights. Construction is
    cheap and side-effect-free so the dispatch path and unit tests can build the
    backend without the wheels or a GPU.

    Args:
        labels: Default class vocabulary (non-empty); one pass per label.
        model_id: Identifier embedded in every emitted ``ObjectsMetadata``.
        weights_source: HF repo id, optionally ``repo@<sha>`` (e.g.
            ``facebook/sam3@3c879f39…``).
        score_threshold: Minimum instance score to keep a detection.
        device: ``"auto"`` picks ``cuda`` when available else ``cpu``; or pass an
            explicit ``"cpu"`` / ``"cuda"`` / ``"cuda:N"``.

    Raises:
        ROSConfigError: If ``labels`` is empty.
    """

    def __init__(
        self,
        *,
        labels: list[str],
        model_id: str,
        weights_source: str,
        score_threshold: float = 0.5,
        device: str = "auto",
    ) -> None:
        """Store config; the model/processor load is deferred to first detect()."""
        if not labels:
            raise ROSConfigError("Sam3Detector requires at least one label")
        self.kind = "objects"
        self._labels = list(labels)
        self._model_id = model_id
        self._weights_source = weights_source
        self._score_threshold = score_threshold
        self._device_pref = device
        # Lazily populated on first detect(); ``Any`` as in OmDetTurboDetector.
        self._model: Any = None
        self._processor: Any = None
        self._torch: Any = None
        self._dtype: Any = None
        self._device: str = "cpu"
        self._shared: SharedSam3 | None = None
        self._weights_checked = False

    def check_weights(self) -> None:
        """Refuse weights of 8 bits or fewer without OpenRAL Pro (ADR-0123), before any load.

        The owner calls it once at start-up; ``acquire_sam3`` checks again when it loads the
        model, for every backend that shares it. From then on the source is the commit that
        was checked.

        Raises:
            ROSConfigError: See ``quantization_gate.require_pro_for_checkpoint``.
        """
        if self._weights_checked:
            return
        self._weights_source, self._weights_checked = require_pro_for_checkpoint(
            self._weights_source, what=f"rSkill {self._model_id!r}"
        )

    def _ensure_ready(self) -> None:
        """Take a reference on the process's shared SAM 3 (``acquire_sam3``) on first use."""
        if self._model is not None:
            return
        self._shared = acquire_sam3(self._weights_source, self._device_pref)
        self._torch = self._shared.torch
        self._device = self._shared.device
        self._dtype = self._shared.dtype
        self._processor = self._shared.processor
        self._model = self._shared.model

    def set_query(self, text: str) -> None:
        """Override the persistent class vocabulary (the ``detector_query`` topic).

        Raises:
            ROSConfigError: If ``text`` yields no non-empty class.
        """
        self._labels = query_to_classes(text)

    def detect(
        self, frame_bgr: bytes, width: int, height: int, sensor_id: str
    ) -> ObjectsMetadata | None:
        """Locate every label of the current vocabulary on a raw BGR frame.

        Args:
            frame_bgr: Raw BGR bytes from the GStreamer appsink (``w*h*3`` bytes).
            width: Frame width in pixels.
            height: Frame height in pixels.
            sensor_id: Sensor name forwarded to the emitted metadata.

        Returns:
            ``ObjectsMetadata`` sorted by descending confidence, or ``None`` if
            no instance survives the threshold.
        """
        return self._detect_classes(frame_bgr, width, height, sensor_id, self._labels)

    def detect_with_query(
        self,
        frame_bgr: bytes,
        width: int,
        height: int,
        sensor_id: str,
        query: str,
        score_threshold: float | None = None,
    ) -> ObjectsMetadata | None:
        """One-shot locate for ``query`` without mutating the persistent vocabulary.

        Backs the read-only ``locate_in_view`` service. ``query`` is parsed via
        ``query_to_classes``; ``score_threshold`` overrides the configured floor
        for this call only.

        Raises:
            ROSConfigError: If ``query`` yields no non-empty class.
        """
        return self._detect_classes(
            frame_bgr, width, height, sensor_id, query_to_classes(query), score_threshold
        )

    def _detect_classes(
        self,
        frame_bgr: bytes,
        width: int,
        height: int,
        sensor_id: str,
        classes: list[str],
        score_threshold: float | None = None,
    ) -> ObjectsMetadata | None:
        """Run one SAM 3 pass per class on one BGR frame and merge the instances."""
        import numpy as np  # noqa: PLC0415 — lazy: keep numpy off the import path

        self._ensure_ready()
        try:
            bgr = np.frombuffer(frame_bgr, dtype=np.uint8).reshape(height, width, 3)
        except ValueError:
            # Byte length doesn't match width*height*3 — caps mismatch upstream; drop.
            return None
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        threshold = self._score_threshold if score_threshold is None else score_threshold

        labels: list[str] = []
        scores: list[float] = []
        boxes: list[tuple[float, float, float, float]] = []
        contours: list[list[tuple[float, float]] | None] = []
        cuda = self._device.startswith("cuda")
        for label in classes:
            result = None
            try:
                result = self._infer(rgb, label, threshold, height, width)
            except self._torch.cuda.OutOfMemoryError:
                if not cuda:
                    raise
            if result is None:
                # The GPU is shared with the dispatched policy: hand back our cache, retry
                # once. Out here, not in the except block: there the traceback still holds
                # the failed pass's frames, and with them the tensors this must free.
                self._torch.cuda.empty_cache()
                log.warning("sam3_detector.oom_retry", label=label, sensor_id=sensor_id)
                result = self._infer(rgb, label, threshold, height, width)
            found = [float(s) for s in result["scores"].tolist()]
            labels += [label] * len(found)
            scores += found
            boxes += [(b[0], b[1], b[2], b[3]) for b in result["boxes"].tolist()]
            # Masks come back at target_sizes, i.e. the frame the boxes are in.
            contours += [mask_contour(m) for m in result["masks"].cpu().numpy()]
            result = None  # drop the GPU masks before the cache flush below
        if cuda:
            # Return the activation cache so a co-resident policy can't be starved by it.
            self._torch.cuda.empty_cache()

        return build_objects_metadata_from_results(
            labels=labels,
            scores=scores,
            boxes_xyxy=boxes,
            width=width,
            height=height,
            model_id=self._model_id,
            sensor_id=sensor_id,
            score_threshold=threshold,
            contours=contours,
        )

    def _infer(
        self, rgb: NDArray[np.uint8], label: str, threshold: float, height: int, width: int
    ) -> dict[str, Any]:
        """One SAM 3 forward pass for one text prompt, post-processed at frame size.

        Holds ``SAM3_FORWARD_LOCK``: a co-resident SAM 3 user in this process (the
        point segmenter) never runs its pass at the same time.
        """
        inputs = self._processor(images=rgb, text=label, return_tensors="pt").to(self._device)
        inputs = {k: (v.to(self._dtype) if v.is_floating_point() else v) for k, v in inputs.items()}
        with SAM3_FORWARD_LOCK, self._torch.inference_mode():
            outputs = self._model(**inputs)
            result: dict[str, Any] = self._processor.post_process_instance_segmentation(
                outputs,
                threshold=threshold,
                mask_threshold=_MASK_THRESHOLD,
                target_sizes=[(height, width)],
            )[0]
        return result

    def close(self) -> None:
        """Drop this detector's reference on the shared SAM 3 (the last one frees VRAM)."""
        shared, self._shared = self._shared, None
        self._model = None
        self._processor = None
        if shared is not None:
            release_sam3(shared)
