"""Tests for the in-process SAM 3 locator backend (``engine: sam3_hf``).

Three tiers:

* **Manifest + dispatch** (always run, no torch/GPU): the real
  ``rskills/sam3-locator`` manifest validates and ``build_manifest_detector``
  builds a ``Sam3Detector`` (construction is lazy, no model load).
* **Per-label pass → ``ObjectsMetadata``** (always run, no torch/GPU): a
  scripted stand-in for ``Sam3Model`` / ``Sam3Processor`` checks the backend's
  own logic — one pass per query label, BGR→RGB, bf16 cast of float inputs
  only, per-call threshold, label naming, merge and sort. The stand-in sits at
  the transformers boundary; the real model is covered by the e2e tier.
* **Real end-to-end** (gated): the real ``facebook/sam3`` weights on the real
  ``coco_sample.jpg`` fixture. Skipped without a CUDA GPU or a Hub token with
  access to the gated repo (CLAUDE.md §1.12).
"""

from __future__ import annotations

import contextlib
import importlib.util
import pathlib
import sys
import types
from typing import Any

import pytest
from openral_core import ObjectsMetadata
from openral_runner.backends.gstreamer.sam3_detector import Sam3Detector

_REPO = pathlib.Path(__file__).resolve().parents[2]
_MANIFEST = _REPO / "rskills" / "sam3-locator" / "rskill.yaml"
_CONTINUOUS = _REPO / "rskills" / "sam3-continuous" / "rskill.yaml"
_FIXTURES = pathlib.Path(__file__).parent / "fixtures"


# --------------------------------------------------------------------------
# Manifest validation + dispatch (no GPU/torch).
# --------------------------------------------------------------------------


def test_sam3_manifest_validates_as_on_demand_locator() -> None:
    from openral_core.schemas import (
        DetectorEngine,
        DetectorMode,
        RSkillLicensePosture,
        RSkillManifest,
    )

    m = RSkillManifest.from_yaml(str(_MANIFEST))
    assert m.kind == "detector"
    assert m.detector is not None
    assert m.detector.engine is DetectorEngine.SAM3_HF
    assert m.detector.mode is DetectorMode.ON_DEMAND
    # SAM License: vendor terms, never labelled as a permissive SPDX licence.
    assert m.license is RSkillLicensePosture.PROPRIETARY
    assert not m.is_commercial_use_allowed
    # Same default query as the OmDet locator it replaces.
    omdet = RSkillManifest.from_yaml(str(_REPO / "rskills/omdet-turbo-locator/rskill.yaml"))
    assert omdet.detector is not None
    assert m.detector.labels == omdet.detector.labels


def test_sam3_continuous_manifest_is_an_always_on_box_detector() -> None:
    from openral_core.schemas import DetectorEngine, DetectorMode, RSkillManifest
    from openral_runner.backends.gstreamer.detector_factory import detector_node_wiring

    m = RSkillManifest.from_yaml(str(_CONTINUOUS))
    locator = RSkillManifest.from_yaml(str(_MANIFEST))
    assert m.name == "OpenRAL/rskill-sam3-any-continuous-bf16"
    assert m.detector is not None and locator.detector is not None
    assert m.detector.engine is DetectorEngine.SAM3_HF
    assert m.detector.mode is DetectorMode.CONTINUOUS
    # One pass per label: the always-on vocabulary stays short.
    assert m.detector.labels == ["box"]
    assert m.license == locator.license and m.weights_uri == locator.weights_uri
    assert detector_node_wiring(m.detector.mode).run_continuous_leg


def test_build_manifest_detector_dispatches_sam3() -> None:
    from openral_core.schemas import RSkillManifest
    from openral_runner.backends.gstreamer.detector_factory import build_manifest_detector
    from openral_runner.backends.gstreamer.objects_detector import DetectorTier

    m = RSkillManifest.from_yaml(str(_MANIFEST))
    assert m.detector is not None
    det, tier = build_manifest_detector(m)
    try:
        assert tier is DetectorTier.SAM3_HF
        assert isinstance(det, Sam3Detector)
        assert det._labels == m.detector.labels
        assert det._score_threshold == m.detector.score_threshold
        # The @sha pin survives into the backend; split into revision= at load.
        assert det._weights_source == "facebook/sam3@3c879f39826c281e95690f02c7821c4de09afae7"
        assert hasattr(det, "set_query") and hasattr(det, "detect_with_query")
    finally:
        det.close()


# --------------------------------------------------------------------------
# Per-label passes → ObjectsMetadata (scripted transformers stand-in).
# --------------------------------------------------------------------------


class _List(list[Any]):
    """A list with ``tolist()``, as the post-processor's tensors have."""

    def tolist(self) -> list[Any]:
        return list(self)


class _Tensor:
    def __init__(self, floating: bool) -> None:
        self.floating = floating
        self.dtype: object = "fp32" if floating else "int64"

    def is_floating_point(self) -> bool:
        return self.floating

    def to(self, dtype: object) -> _Tensor:
        self.dtype = dtype
        return self


class _Batch(dict[str, Any]):
    device = "unset"

    def to(self, device: str) -> _Batch:
        self.device = device
        return self


class _Masks:
    """The post-processor's mask tensor: ``.cpu().numpy()`` gives ``(N, H, W)`` bool."""

    def __init__(self, masks: list[Any]) -> None:
        self.masks = masks

    def cpu(self) -> _Masks:
        return self

    def numpy(self) -> list[Any]:
        return self.masks


def _rect_mask(box: list[float], w: int = 640, h: int = 480) -> Any:
    import numpy as np

    m = np.zeros((h, w), dtype=bool)
    m[int(box[1]) : int(box[3]), int(box[0]) : int(box[2])] = True
    return m


class _Processor:
    """Scripted ``Sam3Processor``: per-label instances, records every call."""

    def __init__(self, per_label: dict[str, list[tuple[float, list[float]]]]) -> None:
        self.per_label = per_label
        self.images: list[Any] = []
        self.texts: list[str] = []
        self.thresholds: list[float] = []
        self.batches: list[_Batch] = []

    def __call__(self, *, images: Any, text: str, return_tensors: str) -> _Batch:
        self.images.append(images)
        self.texts.append(text)
        batch = _Batch(pixel_values=_Tensor(floating=True), input_ids=_Tensor(floating=False))
        self.batches.append(batch)
        return batch

    def post_process_instance_segmentation(
        self,
        outputs: str,
        *,
        threshold: float,
        mask_threshold: float,
        target_sizes: list[tuple[int, int]],
    ) -> list[dict[str, Any]]:
        self.thresholds.append(threshold)
        found = [(s, b) for s, b in self.per_label.get(outputs, []) if s >= threshold]
        return [
            {
                "scores": _List(s for s, _ in found),
                "boxes": _List(b for _, b in found),
                "masks": _Masks([_rect_mask(b) for _, b in found]),
            }
        ]


class _Model:
    """Scripted ``Sam3Model``: its output names the label it was prompted with."""

    def __init__(self, processor: _Processor) -> None:
        self.processor = processor
        self.inputs: list[dict[str, Any]] = []

    def __call__(self, **inputs: Any) -> str:
        self.inputs.append(inputs)
        return self.processor.texts[-1]


def _scripted(det: Sam3Detector, per_label: dict[str, list[tuple[float, list[float]]]]) -> _Model:
    proc = _Processor(per_label)
    model = _Model(proc)
    det._processor = proc
    det._model = model
    det._torch = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
    det._dtype = "bf16"
    return model


def _frame(w: int, h: int) -> bytes:
    px = bytearray(w * h * 3)
    px[0:3] = bytes((1, 2, 3))  # pixel (0, 0): B=1, G=2, R=3
    return bytes(px)


def test_detect_with_query_runs_one_pass_per_label_and_merges() -> None:
    det = Sam3Detector(
        labels=["cup"], model_id="OpenRAL/rskill-sam3-any-locator-bf16", weights_source="x"
    )
    model = _scripted(
        det,
        {
            "box": [(0.96, [10.2, 20.0, 76.4, 107.0]), (0.61, [200.0, 30.0, 260.0, 90.0])],
            "can": [(0.4, [5.0, 5.0, 15.0, 15.0])],  # below the per-call floor
            "bottle": [(0.8, [300.0, 40.0, 330.0, 140.0])],
        },
    )
    md = det.detect_with_query(
        _frame(640, 480), 640, 480, "head_zed", "box, can, bottle", score_threshold=0.5
    )

    proc = model.processor
    assert proc.texts == ["box", "can", "bottle"]  # one pass per label, query order
    assert proc.thresholds == [0.5, 0.5, 0.5]  # per-call override reaches the post-processor
    rgb = proc.images[0]
    assert rgb.shape == (480, 640, 3) and list(rgb[0, 0]) == [3, 2, 1]  # BGR -> RGB
    batch = model.inputs[0]
    assert batch["pixel_values"].dtype == "bf16" and batch["input_ids"].dtype == "int64"

    assert isinstance(md, ObjectsMetadata)
    assert md.sensor_id == "head_zed"
    assert md.model_id == "OpenRAL/rskill-sam3-any-locator-bf16"
    assert (md.frame_width, md.frame_height) == (640, 480)
    assert [d.label for d in md.detections] == ["box", "bottle", "box"]
    assert [d.confidence for d in md.detections] == pytest.approx([0.96, 0.8, 0.61])
    assert md.detections[0].bbox_xyxy == (10, 20, 76, 107)
    # Each instance mask becomes its outline, in the bbox's pixel frame.
    assert sorted(md.detections[0].contour or []) == [
        (10.0, 20.0),
        (10.0, 106.0),
        (75.0, 20.0),
        (75.0, 106.0),
    ]
    assert det._labels == ["cup"]  # one-shot query leaves the vocabulary alone


def test_detect_uses_vocabulary_and_configured_threshold() -> None:
    det = Sam3Detector(labels=["cup"], model_id="m", weights_source="x", score_threshold=0.7)
    model = _scripted(det, {"box": [(0.9, [1.0, 1.0, 9.0, 9.0])]})
    assert det.detect(_frame(64, 48), 64, 48, "cam") is None  # nothing for "cup"
    det.set_query("box")
    md = det.detect(_frame(64, 48), 64, 48, "cam")
    assert md is not None and [d.label for d in md.detections] == ["box"]
    assert model.processor.thresholds == [0.7, 0.7]


def test_cuda_oom_frees_the_cache_and_retries_once() -> None:
    class _OOMError(Exception):
        pass

    det = Sam3Detector(labels=["box"], model_id="m", weights_source="x")
    model = _scripted(det, {"box": [(0.9, [1.0, 1.0, 9.0, 9.0])]})
    freed: list[bool] = []  # per empty_cache call: was an exception still being handled?
    det._torch = types.SimpleNamespace(
        inference_mode=contextlib.nullcontext,
        cuda=types.SimpleNamespace(
            OutOfMemoryError=_OOMError,
            empty_cache=lambda: freed.append(sys.exc_info()[0] is not None),
        ),
    )
    det._device = "cuda"
    real_call, calls = _Model.__call__, []

    def flaky(self: _Model, **inputs: Any) -> str:
        calls.append(1)
        if len(calls) == 1:
            raise _OOMError("CUDA out of memory")
        return real_call(self, **inputs)

    model.__class__ = type("_Flaky", (_Model,), {"__call__": flaky})
    md = det.detect(_frame(64, 48), 64, 48, "cam")
    assert md is not None and [d.label for d in md.detections] == ["box"]
    assert len(calls) == 2  # retried once after the OOM
    # Once to make room, once to hand the cache back after the pass. Never inside the except
    # block: there the traceback keeps the failed pass's tensors, and nothing is freed.
    assert freed == [False, False]


def test_mask_contour_caps_points_and_skips_empty_masks() -> None:
    import numpy as np
    from openral_runner.backends.gstreamer.sam3_detector import mask_contour

    assert mask_contour(np.zeros((32, 32), dtype=bool)) is None
    yy, xx = np.mgrid[:400, :400]
    star = np.zeros((400, 400), dtype=bool)
    # A 12-point star plus a stray blob: the larger outline wins, a polygon of
    # at least the star's 24 vertices, within the 64-point cap.
    angle = np.arctan2(yy - 200, xx - 200)
    radius = np.hypot(yy - 200, xx - 200)
    star[radius < 120 + 70 * np.sign(np.cos(12 * angle))] = True
    star[2:6, 2:6] = True
    outline = mask_contour(star)
    assert outline is not None and 24 <= len(outline) <= 64
    assert min(x for x, _ in outline) > 6
    assert all(0 <= x < 400 and 0 <= y < 400 for x, y in outline)


def test_detect_drops_frame_with_wrong_byte_length() -> None:
    det = Sam3Detector(labels=["box"], model_id="m", weights_source="x")
    model = _scripted(det, {})
    assert det.detect(b"\x00" * 10, 64, 48, "cam") is None
    assert model.inputs == []


# --------------------------------------------------------------------------
# Real end-to-end (GPU + gated facebook/sam3 access).
# --------------------------------------------------------------------------


def _cuda_present() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available())


def _sam3_weights_unreachable(manifest: pathlib.Path) -> str | None:
    """Why the pinned gated SAM 3 snapshot can't load here, or ``None`` when it can.

    A cached snapshot loads with no network or token; otherwise it downloads only with a
    token and the Hub reachable. The reason matches ``[capability_gaps.hf-cache]``.
    """
    from huggingface_hub import constants, get_token, try_to_load_from_cache
    from openral_core.schemas import RSkillManifest
    from openral_rskill import split_repo_revision

    uri = RSkillManifest.from_yaml(str(manifest)).weights_uri or ""
    repo, rev = split_repo_revision(uri.removeprefix("hf://"))
    if isinstance(try_to_load_from_cache(repo, "model.safetensors", revision=rev), str):
        return None
    if constants.HF_HUB_OFFLINE or get_token() is None:
        return (
            f"{repo}@{rev} is not in the local HF cache, and the gated repo needs an HF "
            "token whose account accepted the SAM License, online, to fetch it"
        )
    return None


@pytest.mark.skipif(not _cuda_present(), reason="requires a CUDA GPU (CLAUDE.md §1.12)")
def test_e2e_locates_cats_and_remotes_on_coco_sample() -> None:
    if (reason := _sam3_weights_unreachable(_MANIFEST)) is not None:
        pytest.skip(reason)
    # coco_sample.jpg: two cats and two remotes on a couch.
    import numpy as np
    from openral_core.schemas import RSkillManifest
    from openral_runner.backends.gstreamer.detector_factory import build_manifest_detector
    from PIL import Image

    img = Image.open(_FIXTURES / "coco_sample.jpg").convert("RGB")
    w, h = img.size
    bgr = np.asarray(img)[:, :, ::-1].tobytes()

    det, _ = build_manifest_detector(RSkillManifest.from_yaml(str(_MANIFEST)))
    try:
        md = det.detect_with_query(bgr, w, h, "coco_cam", "cat, remote control")
    finally:
        det.close()

    assert md is not None
    labels = [d.label for d in md.detections]
    assert labels.count("cat") == 2, labels
    assert labels.count("remote control") >= 1, labels
    for d in md.detections:
        x1, y1, x2, y2 = d.bbox_xyxy
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        assert 0.5 <= d.confidence <= 1.0
        # The mask outline is present and sits on the box. SAM 3's box and mask come
        # from separate heads: on this frame the mask overhangs its box by <= 3 px.
        assert d.contour is not None and 3 <= len(d.contour) <= 64
        assert all(x1 - 4 <= x <= x2 + 4 and y1 - 4 <= y <= y2 + 4 for x, y in d.contour)
