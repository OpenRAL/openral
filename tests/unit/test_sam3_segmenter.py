"""Tests for the shared SAM 3 cache and the SAM 3 point segmenter (``engine: sam3_hf``).

Three tiers, as in ``test_sam3_detector.py``:

* **Manifest + dispatch** (always run): the real ``rskills/sam3-grasped-object-mask``
  manifest validates and ``build_manifest_segmenter`` builds a ``Sam3PointSegmenter``.
* **Cache + backend logic** (always run, no GPU): a scripted stand-in for the
  ``transformers`` SAM 3 classes, at the import boundary, checks the refcount, the
  backbone swap and the forward-pass lock; a scripted tracker checks the segmenter's
  prompt packing, dtype cast and area-ascending candidates.
* **Real end-to-end** (gated): the real ``facebook/sam3`` weights on ``coco_sample.jpg``,
  detector and segmenter sharing one backbone. Skipped without a CUDA GPU or a Hub token
  with access to the gated repo (CLAUDE.md §1.12).
"""

from __future__ import annotations

import pathlib
import sys
import types
from collections.abc import Iterator
from typing import Any, ClassVar

import numpy as np
import pytest
import tomllib
from openral_core.exceptions import ROSConfigError, ROSRuntimeError
from openral_core.schemas import DetectorMode, RSkillManifest, SegmenterEngine
from openral_runner.backends.gstreamer import sam3_shared
from openral_runner.backends.gstreamer.detector_factory import detector_node_wiring
from openral_runner.backends.gstreamer.sam3_detector import Sam3Detector
from openral_runner.backends.gstreamer.sam3_segmenter import Sam3PointSegmenter
from openral_runner.backends.gstreamer.sam3_shared import (
    SAM3_FORWARD_LOCK,
    acquire_sam3,
    release_sam3,
)
from openral_runner.backends.gstreamer.segmenter_factory import build_manifest_segmenter
from safetensors.numpy import save

from tests.unit.fakes.fake_hub import fake_hub, use_hub
from tests.unit.fakes.tiny_sam3 import tiny_sam3_files, tiny_sam3_tracker

torch = pytest.importorskip("torch")

_REPO = pathlib.Path(__file__).resolve().parents[2]
_MANIFEST = _REPO / "rskills" / "sam3-grasped-object-mask" / "rskill.yaml"
_LOCATOR = _REPO / "rskills" / "sam3-locator" / "rskill.yaml"
_SAM3, _OTHER = (f"facebook/sam3@{digit * 40}" for digit in "ab")
_FIXTURES = pathlib.Path(__file__).parent / "fixtures"


# --------------------------------------------------------------------------
# Manifest + dispatch.
# --------------------------------------------------------------------------


def test_manifest_is_a_sam3_segmenter_on_the_locators_weights() -> None:
    m = RSkillManifest.from_yaml(str(_MANIFEST))
    locator = RSkillManifest.from_yaml(str(_LOCATOR))
    assert m.name == "OpenRAL/rskill-sam3-any-grasped_object_mask"
    assert m.kind == "segmenter" and m.segmenter is not None
    assert m.segmenter.engine is SegmenterEngine.SAM3_HF
    assert m.weights_uri == locator.weights_uri and m.license == locator.license

    seg = build_manifest_segmenter(m)
    assert isinstance(seg, Sam3PointSegmenter)
    assert seg.model_id == m.name and seg.kind == "segmenter"
    assert seg._weights_source == "facebook/sam3@3c879f39826c281e95690f02c7821c4de09afae7"
    seg.close()  # nothing loaded: a no-op


def test_continuous_leg_on_runs_an_on_demand_locator_s_publish_leg() -> None:
    on = detector_node_wiring(DetectorMode.ON_DEMAND, continuous_leg="on")
    assert on.run_continuous_leg and on.serve_on_demand
    auto = detector_node_wiring(DetectorMode.ON_DEMAND, continuous_leg="auto")
    assert not auto.run_continuous_leg and auto.serve_on_demand
    assert detector_node_wiring(DetectorMode.CONTINUOUS, continuous_leg="on").run_continuous_leg
    with pytest.raises(ROSConfigError, match="continuous_leg"):
        detector_node_wiring(DetectorMode.ON_DEMAND, continuous_leg="yes")


# --------------------------------------------------------------------------
# Shared cache (scripted transformers at the import boundary).
# --------------------------------------------------------------------------


class _Loaded:
    """A ``from_pretrained`` result: ``.to`` / ``.eval`` chain, a backbone and a neck."""

    loads: ClassVar[list[str]] = []
    moved: ClassVar[list[str]] = []
    missing: ClassVar[set[str]] = set()  # what the load report says the checkpoint lacked

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.vision_encoder = types.SimpleNamespace(backbone=object(), neck=object())
        self.device = "unset"

    @classmethod
    def from_pretrained(
        cls, repo: str, *, revision: str, dtype: Any, output_loading_info: bool
    ) -> tuple[_Loaded, dict[str, set[str]]]:
        assert output_loading_info  # without the report a random head looks like a loaded one
        cls.loads.append(f"{cls.__name__}:{repo}@{revision}")
        return cls(cls.__name__), {"missing_keys": cls.missing}

    def to(self, device: str) -> _Loaded:
        self.device = device
        self.moved.append(self.kind)
        return self

    def eval(self) -> _Loaded:
        return self


class _Processor:
    @classmethod
    def from_pretrained(cls, repo: str, *, revision: str) -> _Processor:
        return cls()


@pytest.fixture
def fake_transformers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> Iterator[list[str]]:
    """The load is scripted; the check of the weights before it reads a Hub on loopback."""
    module = types.ModuleType("transformers")
    module.__version__ = "5.5.4"  # type: ignore[attr-defined]  # reason: a built module
    for name in ("Sam3Model", "Sam3TrackerModel"):
        setattr(module, name, type(name, (_Loaded,), {}))
    module.Sam3Processor = type("Sam3Processor", (_Processor,), {})  # type: ignore[attr-defined]
    module.Sam3TrackerProcessor = type("Sam3TrackerProcessor", (_Processor,), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", module)
    _Loaded.loads, _Loaded.moved = [], []
    monkeypatch.setattr(sam3_shared, "_REFUSED", {})
    files = {"config.json": b"{}", "model.safetensors": save({"w": np.ones((8, 8), np.float16)})}
    with fake_hub("facebook/sam3", "a" * 40, files) as hub:
        hub.commits["b" * 40] = files
        use_hub(hub.url, tmp_path / "hub", monkeypatch)
        yield _Loaded.loads


def test_one_model_per_weights_and_device_refcounted(fake_transformers: list[str]) -> None:
    a = acquire_sam3(_SAM3, "cpu")
    b = acquire_sam3(_SAM3, "cpu")
    assert a is b and a.users == 2
    assert fake_transformers == [f"Sam3Model:{_SAM3}"]  # loaded once, pinned rev
    assert a.dtype is torch.float32 and a.model.device == "cpu"
    other = acquire_sam3(_OTHER, "cpu")
    assert other is not a
    release_sam3(other)

    release_sam3(a)
    assert a.model is not None  # one user left: the model stays
    release_sam3(b)
    assert a.model is None and a.key not in sam3_shared._CACHE
    # The next acquire loads afresh.
    c = acquire_sam3(_SAM3, "cpu")
    assert c is not a and len(fake_transformers) == 3
    release_sam3(c)


def test_tracker_reuses_the_detectors_backbone(fake_transformers: list[str]) -> None:
    det = acquire_sam3(_SAM3, "cpu")
    seg = acquire_sam3(_SAM3, "cpu", tracker=True)
    assert seg is det and det.users == 2
    tracker = det.tracker_model
    assert tracker is not None and tracker.device == "cpu"
    assert tracker.vision_encoder.backbone is det.model.vision_encoder.backbone
    assert tracker.vision_encoder.neck is not det.model.vision_encoder.neck  # own neck
    assert det.tracker_processor is not None
    # A second tracker user loads nothing more.
    again = acquire_sam3(_SAM3, "cpu", tracker=True)
    assert fake_transformers == [
        f"Sam3Model:{_SAM3}",
        f"Sam3TrackerModel:{_SAM3}",
    ]
    for _ in range(3):
        release_sam3(again)
    assert det.model is None and det.tracker_model is None


def test_a_tracker_that_fails_to_load_leaves_no_ownerless_model(
    fake_transformers: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tracker load that raises (CUDA OOM) uncaches a model nobody holds; a held one stays."""
    import transformers

    def boom(cls: Any, /, repo: str, **_: Any) -> Any:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(transformers.Sam3TrackerModel, "from_pretrained", classmethod(boom))
    with pytest.raises(RuntimeError, match="out of memory"):
        acquire_sam3(_SAM3, "cpu", tracker=True)
    assert (_SAM3, "cpu") not in sam3_shared._CACHE  # nobody could release it
    det = acquire_sam3(_SAM3, "cpu")
    with pytest.raises(RuntimeError, match="out of memory"):
        acquire_sam3(_SAM3, "cpu", tracker=True)
    assert det.users == 1 and det.model is not None  # the locator keeps serving
    release_sam3(det)


def test_a_tracker_processor_that_fails_publishes_no_half_tracker(
    fake_transformers: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tracker's model and processor land together: a failed processor load is retried."""
    import transformers

    original = transformers.Sam3TrackerProcessor.from_pretrained

    def boom(cls: Any, repo: str, *, revision: str) -> Any:
        raise RuntimeError("processor download failed")

    det = acquire_sam3(_SAM3, "cpu")
    monkeypatch.setattr(transformers.Sam3TrackerProcessor, "from_pretrained", classmethod(boom))
    with pytest.raises(RuntimeError, match="processor download failed"):
        acquire_sam3(_SAM3, "cpu", tracker=True)
    assert det.tracker_model is None and det.tracker_processor is None
    monkeypatch.setattr(transformers.Sam3TrackerProcessor, "from_pretrained", original)
    seg = acquire_sam3(_SAM3, "cpu", tracker=True)
    assert seg.tracker_model is not None and seg.tracker_processor is not None
    release_sam3(seg)
    release_sam3(det)


def test_gated_weights_without_access_raise_a_typed_actionable_error(
    fake_transformers: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 401/403 (transformers raises OSError) names the licence page and HF_TOKEN."""
    import transformers

    def gated(cls: Any, /, repo: str, **_: Any) -> Any:
        raise OSError(f"You are trying to access a gated repo {repo}. 401 Client Error")

    monkeypatch.setattr(transformers.Sam3Model, "from_pretrained", classmethod(gated))
    with pytest.raises(ROSRuntimeError, match=r"huggingface\.co/facebook/sam3.*HF_TOKEN"):
        acquire_sam3(_SAM3, "cpu")
    assert (_SAM3, "cpu") not in sam3_shared._CACHE


def test_a_tracker_with_missing_weights_is_refused_not_served(
    fake_transformers: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #886: a head the checkpoint did not fill is random; the locator keeps serving."""
    import transformers

    monkeypatch.setattr(
        transformers.Sam3TrackerModel, "missing", {"mask_decoder.a", "prompt_encoder.b"}
    )
    with pytest.raises(ROSRuntimeError, match=r"Sam3TrackerModel.* 2 .*transformers 5\.5\.4"):
        acquire_sam3(_SAM3, "cpu", tracker=True)
    assert (_SAM3, "cpu") not in sam3_shared._CACHE
    det = acquire_sam3(_SAM3, "cpu")
    with pytest.raises(ROSRuntimeError, match=r"mask_decoder\.a"):
        acquire_sam3(_SAM3, "cpu", tracker=True)
    assert det.users == 1 and det.model is not None and det.tracker_model is None
    release_sam3(det)


def test_no_model_reaches_the_device_before_both_are_known_whole(
    fake_transformers: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused tracker must not leave the detector's 1.6 GiB in the CUDA allocator."""
    import transformers

    monkeypatch.setattr(transformers.Sam3TrackerModel, "missing", {"mask_decoder.a"})
    for _ in range(2):  # the retry of an activation reads neither model again
        with pytest.raises(ROSRuntimeError, match=r"mask_decoder\.a"):
            acquire_sam3(_SAM3, "cpu", tracker=True)
    assert _Loaded.moved == []
    assert fake_transformers == [f"Sam3Model:{_SAM3}", f"Sam3TrackerModel:{_SAM3}"]


def test_a_refused_model_is_not_read_again_on_every_detection(
    fake_transformers: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The detector loads on its first tick: each later tick would read gigabytes again."""
    import transformers

    monkeypatch.setattr(transformers.Sam3Model, "missing", {"detr_decoder.a"})
    from openral_rskill.quantization_gate import require_finished_check

    checks: list[str] = []

    def counted(source: str, *, what: str) -> str:
        checks.append(source)
        return require_finished_check(source, what=what)

    monkeypatch.setattr(sam3_shared, "require_finished_check", counted)
    det = Sam3Detector(labels=["box"], model_id="d", weights_source=_SAM3, device="cpu")
    for _ in range(3):
        with pytest.raises(ROSRuntimeError, match=r"detr_decoder\.a"):
            det.detect(bytes(4 * 4 * 3), 4, 4, "cam")
    assert fake_transformers == [f"Sam3Model:{_SAM3}"]
    assert checks == [_SAM3]  # nor is the Hub asked again
    # Another commit is another checkpoint.
    monkeypatch.setattr(transformers.Sam3Model, "missing", set())
    release_sam3(acquire_sam3(_OTHER, "cpu"))


def test_a_refusal_of_a_branch_is_not_remembered(
    fake_transformers: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The branch can hold a whole checkpoint by the next load."""
    import transformers

    monkeypatch.setattr(transformers.Sam3Model, "missing", {"detr_decoder.a"})
    with pytest.raises(ROSRuntimeError):
        sam3_shared._load_complete(transformers.Sam3Model, "facebook/sam3", "main", torch.float32)
    assert sam3_shared._REFUSED == {}


def test_a_real_detector_checkpoint_without_its_mask_decoder_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The real transformers loads this without an error, with a random mask decoder."""
    pytest.importorskip("transformers")
    with fake_hub("facebook/sam3", "a" * 40, tiny_sam3_files(drop="mask_decoder.")) as hub:
        use_hub(hub.url, tmp_path / "hub", monkeypatch)
        monkeypatch.setattr(sam3_shared, "_REFUSED", {})
        with pytest.raises(ROSRuntimeError, match=r"Sam3Model from .*mask_decoder\."):
            acquire_sam3(_SAM3, "cpu")
    assert (_SAM3, "cpu") not in sam3_shared._CACHE


def test_a_real_tracker_checkpoint_loads_whole_and_is_refused_headless(
    tmp_path: pathlib.Path,
) -> None:
    transformers = pytest.importorskip("transformers")
    model = tiny_sam3_tracker()
    model.save_pretrained(tmp_path / "whole")
    headless = {k: v for k, v in model.state_dict().items() if "mask_decoder." not in k}
    model.save_pretrained(tmp_path / "headless", state_dict=headless)

    def load(name: str) -> Any:
        return sam3_shared._load_complete(
            transformers.Sam3TrackerModel, str(tmp_path / name), "main", torch.float32
        )

    assert isinstance(load("whole"), transformers.Sam3TrackerModel)
    with pytest.raises(ROSRuntimeError, match=r"mask_decoder\."):
        load("headless")
    # A folder can be repaired in place, so its refusal is not remembered.
    model.save_pretrained(tmp_path / "headless")
    assert isinstance(load("headless"), transformers.Sam3TrackerModel)


def test_the_refusal_names_the_transformers_pin_of_the_group_it_tells_to_install() -> None:
    groups = tomllib.loads((_REPO / "pyproject.toml").read_text())["dependency-groups"]
    assert f"transformers{sam3_shared._TRANSFORMERS_PIN}" in groups["omdet"]


def test_closing_the_segmenter_leaves_the_detector_loaded(fake_transformers: list[str]) -> None:
    det = Sam3Detector(labels=["box"], model_id="d", weights_source=_SAM3, device="cpu")
    seg = Sam3PointSegmenter(model_id="s", weights_source=_SAM3, device="cpu")
    det._ensure_ready()
    seg._ensure_ready()
    assert seg._model.vision_encoder.backbone is det._model.vision_encoder.backbone
    shared = det._shared
    assert shared is not None and shared.users == 2
    seg.close()  # a lifecycle deactivate between skills
    assert shared.users == 1 and shared.model is det._model is not None
    det.close()
    assert shared.users == 0 and shared.model is None


# --------------------------------------------------------------------------
# Sam3PointSegmenter (scripted tracker processor / model).
# --------------------------------------------------------------------------


class _Batch(dict[str, Any]):
    def to(self, device: str) -> _Batch:
        return self


class _TrackerProcessor:
    """Scripted ``Sam3TrackerProcessor``: records prompts, returns real tensors."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, *, images: Any, return_tensors: str, **prompts: Any) -> _Batch:
        self.calls.append(prompts)
        w, h = images.size
        return _Batch(
            pixel_values=torch.zeros(1, 3, 4, 4),
            original_sizes=torch.tensor([[h, w]]),
            input_points=torch.tensor([[[[1003.0, 6.0]]]]),
            input_labels=torch.tensor([[[1]]]),
        )

    def post_process_masks(self, masks: Any, original_sizes: Any) -> list[Any]:
        assert masks.dtype is torch.float32  # bf16 logits are cast before interpolation
        return [masks > 0]


class _TrackerModel:
    """Scripted ``Sam3TrackerModel``: three nested square masks of the frame's size."""

    def __init__(self, h: int, w: int) -> None:
        self.h, self.w = h, w
        self.inputs: list[dict[str, Any]] = []
        self.lock_held: list[bool] = []

    def __call__(self, **inputs: Any) -> Any:
        self.inputs.append(inputs)
        self.lock_held.append(SAM3_FORWARD_LOCK.locked())
        masks = torch.full((1, 3, self.h, self.w), -1.0, dtype=torch.bfloat16)
        for i, side in enumerate((30, 4, 12)):  # subpart / part / whole, out of order
            masks[0, i, :side, :side] = 1.0
        return types.SimpleNamespace(
            pred_masks=masks, iou_scores=torch.tensor([[[0.9, 0.2, 0.5]]], dtype=torch.bfloat16)
        )


def _scripted_segmenter(h: int = 32, w: int = 40) -> tuple[Sam3PointSegmenter, Any, Any]:
    seg = Sam3PointSegmenter(model_id="s", weights_source="x", min_mask_area_px=10)
    proc, model = _TrackerProcessor(), _TrackerModel(h, w)
    seg._processor, seg._model = proc, model
    seg._torch, seg._dtype, seg._device = torch, torch.bfloat16, "cpu"
    return seg, proc, model


def test_segment_packs_prompts_casts_and_orders_by_area() -> None:
    seg, proc, model = _scripted_segmenter()
    frame = bytes(32 * 40 * 3)
    out = seg.segment(
        frame, 40, 32, positive_points=[(5.0, 6.0)], negative_points=[(1.0, 2.0)],
        box_xyxy=(0.0, 0.0, 20.0, 20.0),
    )  # fmt: skip
    assert proc.calls == [
        {
            "input_points": [[[[5.0, 6.0], [1.0, 2.0]]]],
            "input_labels": [[[1, 0]]],
            "input_boxes": [[[0.0, 0.0, 20.0, 20.0]]],
        }
    ]
    sent = model.inputs[0]
    assert sent["pixel_values"].dtype is torch.bfloat16  # the image in the shared dtype
    # Prompt coordinates stay float32: bf16 would move x=1003 to 1004.
    assert sent["input_points"].dtype is torch.float32
    assert sent["input_points"][0, 0, 0, 0].item() == 1003.0
    assert sent["input_labels"].dtype is torch.int64  # integer inputs untouched
    assert "original_sizes" not in sent and sent["multimask_output"] is True
    assert model.lock_held == [True]  # the pass holds the process-wide SAM 3 lock
    # 4x4 (16 px) survives min_mask_area_px=10; area ascending, never by score.
    assert [c.area_px for c in out] == [16, 144, 900]
    assert [c.score_advisory for c in out] == pytest.approx([0.2, 0.5, 0.9], abs=1e-2)
    assert out[0].mask.shape == (32, 40)


def test_segment_validates_like_sam2_before_loading() -> None:
    seg = Sam3PointSegmenter(model_id="s", weights_source="x", max_prompt_points=1)
    with pytest.raises(ROSConfigError, match=r"Sam3PointSegmenter\.segment requires"):
        seg.segment(b"", 2, 2)
    with pytest.raises(ROSConfigError, match="degenerate box"):
        seg.segment(b"", 2, 2, box_xyxy=(1.0, 1.0, 1.0, 2.0))
    with pytest.raises(ROSConfigError, match="max_prompt_points"):
        seg.segment(b"", 2, 2, positive_points=[(0.0, 0.0)], negative_points=[(1.0, 1.0)])
    assert seg._model is None  # nothing loaded on a refused prompt


def test_detector_pass_holds_the_lock() -> None:
    det = Sam3Detector(labels=["box"], model_id="m", weights_source="x")
    held: list[bool] = []

    class _Proc:
        def __call__(self, **_: Any) -> _Batch:
            return _Batch(pixel_values=torch.zeros(1))

        def post_process_instance_segmentation(self, *_: Any, **__: Any) -> list[dict[str, Any]]:
            held.append(SAM3_FORWARD_LOCK.locked())
            empty = torch.zeros(0)
            return [{"scores": empty, "boxes": empty, "masks": torch.zeros(0, 4, 4)}]

    det._processor, det._torch, det._dtype = _Proc(), torch, torch.float32
    det._model = lambda **_: held.append(SAM3_FORWARD_LOCK.locked())
    assert det.detect(bytes(4 * 4 * 3), 4, 4, "cam") is None
    assert held == [True, True] and not SAM3_FORWARD_LOCK.locked()


# --------------------------------------------------------------------------
# Real end-to-end (GPU + gated facebook/sam3 access).
# --------------------------------------------------------------------------


def _cuda_present() -> bool:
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
def test_e2e_segments_a_located_cat_on_the_shared_backbone() -> None:
    if (reason := _sam3_weights_unreachable(_LOCATOR)) is not None:
        pytest.skip(reason)
    import numpy as np
    from openral_runner.backends.gstreamer.detector_factory import build_manifest_detector
    from PIL import Image

    img = Image.open(_FIXTURES / "coco_sample.jpg").convert("RGB")
    w, h = img.size
    bgr = np.asarray(img)[:, :, ::-1].tobytes()
    det, _ = build_manifest_detector(RSkillManifest.from_yaml(str(_LOCATOR)))
    seg = build_manifest_segmenter(RSkillManifest.from_yaml(str(_MANIFEST)))
    try:
        md = det.detect_with_query(bgr, w, h, "coco_cam", "cat")
        assert md is not None and md.detections
        before = torch.cuda.memory_allocated()
        seg.warm_up(width=w, height=h)
        # The tracker head adds tens of MiB beside the locator, not a second SAM 3.
        assert torch.cuda.memory_allocated() - before < 100 * 2**20
        assert seg._model.vision_encoder.backbone is det._model.vision_encoder.backbone
        x1, y1, x2, y2 = md.detections[0].bbox_xyxy
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        out = seg.segment(bgr, w, h, positive_points=[(cx, cy)])
        assert out and [c.area_px for c in out] == sorted(c.area_px for c in out)
        assert all(c.mask.shape == (h, w) and c.mask[int(cy), int(cx)] for c in out)
        # A detector box prompt keeps every hypothesis on the cat (measured >= 0.997 inside).
        boxed = seg.segment(bgr, w, h, box_xyxy=(x1, y1, x2, y2))
        assert boxed
        for c in boxed:
            assert c.mask[y1:y2, x1:x2].sum() / c.area_px > 0.95
        seg.close()
        assert det.detect_with_query(bgr, w, h, "coco_cam", "cat") is not None  # still loaded
    finally:
        seg.close()
        det.close()
