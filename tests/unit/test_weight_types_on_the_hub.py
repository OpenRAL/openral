"""Which files of a Hub checkpoint the Pro 8-bit rule reads, with the real client.

The client talks to a loopback Hub, or is offline with what an earlier start cached.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from huggingface_hub import close_session, hf_hub_download
from openral_core import RSkillManifest
from openral_core.exceptions import ROSConfigError
from openral_rskill import local_snapshot_dir
from openral_rskill.loader import load_rskill_manifest
from openral_rskill.quantization_gate import (
    pro_quantization_installed,
    require_pro_for_checkpoint,
)
from safetensors.numpy import save

from tests.unit.fakes.fake_hub import FakeHub, fake_hub, use_hub

pytestmark = pytest.mark.skipif(
    pro_quantization_installed(), reason="OpenRAL Pro is installed: 8-bit weights are allowed"
)

_REPO = "lerobot/smolvla_libero"
_SHA = "a24f1f3b0c5d4e6f7a8b9c0d1e2f3a4b5c6d7e8f"
_SOURCE = f"hf://{_REPO}@{_SHA}"
_INT8 = save({"q.weight": np.ones((8, 8), np.int8)})
_FP16 = save({"q.weight": np.ones((8, 8), np.float16)})
_NORMALIZER = "policy_preprocessor_step_5_normalizer_processor.safetensors"

Serve = Callable[[Mapping[str, bytes]], FakeHub]


@pytest.fixture
def serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Serve]:
    """Point the client at a loopback Hub with these files, and at an empty cache."""
    opened = []

    def start(files: Mapping[str, bytes]) -> FakeHub:
        context = fake_hub(_REPO, _SHA, files)
        hub = context.__enter__()
        opened.append(context)
        use_hub(hub.url, tmp_path, monkeypatch)
        return hub

    yield start
    close_session()
    for context in opened:
        context.__exit__(None, None, None)


def test_the_second_start_offline_reads_what_our_own_download_cached(
    serve: Serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The download skips ``README.md``, so the client calls its own snapshot incomplete."""
    serve({"model.safetensors": _INT8, "config.json": b"{}", "README.md": b"card"})
    snapshot = Path(local_snapshot_dir(_REPO, revision=_SHA))
    assert not (snapshot / "README.md").exists()
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(_SOURCE, what="second start")


def test_a_whole_cached_checkpoint_does_not_ask_the_hub_again(serve: Serve) -> None:
    hub = serve({"model.safetensors": _FP16, "config.json": b"{}", "README.md": b"card"})
    local_snapshot_dir(_REPO, revision=_SHA)
    hub.asked.clear()
    require_pro_for_checkpoint(_SOURCE, what="second start")
    assert hub.asked == []


@pytest.mark.parametrize("weights", ["model.safetensors", "model-00001-of-00001.safetensors"])
def test_a_partly_cached_checkpoint_is_read_from_the_hub(serve: Serve, weights: str) -> None:
    """An interrupted first download left only the float normalizer in the cache."""
    serve({weights: _INT8, _NORMALIZER: _FP16, "config.json": b"{}"})
    hf_hub_download(_REPO, _NORMALIZER, revision=_SHA)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(_SOURCE, what="after an interrupted download")


@pytest.mark.parametrize("status", [401, 403, 404, 429, 503])
def test_an_error_answer_with_nothing_cached_is_refused(serve: Serve, status: int) -> None:
    """The file itself still downloads, so passing would load it unchecked."""
    hub = serve({"model.safetensors": _INT8})
    hub.listing_status = status
    with pytest.raises(ROSConfigError, match=r"hf auth login.*retry"):
        require_pro_for_checkpoint(_SOURCE, what="first start")
    hf_hub_download(_REPO, "model.safetensors", revision=_SHA)


def test_an_error_answer_with_a_part_cached_is_refused(serve: Serve) -> None:
    hub = serve({"model.safetensors": _INT8, _NORMALIZER: _FP16})
    local_snapshot_dir(_REPO, revision=_SHA, allow_patterns=[_NORMALIZER])
    hub.listing_status = 503
    with pytest.raises(ROSConfigError, match="retry"):
        require_pro_for_checkpoint(_SOURCE, what="second start")


def test_an_error_answer_with_only_the_normalizer_cached_is_refused(serve: Serve) -> None:
    hub = serve({"model.safetensors": _INT8, _NORMALIZER: _FP16})
    hf_hub_download(_REPO, _NORMALIZER, revision=_SHA)  # leaves no file list
    hub.listing_status = 503
    with pytest.raises(ROSConfigError, match="retry"):
        require_pro_for_checkpoint(_SOURCE, what="second start")


@pytest.mark.parametrize("status", [401, 503])
@pytest.mark.parametrize("name", ["model.safetensors", "adapter_model.safetensors", "actor.pth"])
def test_cached_weights_still_load_when_the_hub_answers_with_an_error(
    serve: Serve, status: int, name: str
) -> None:
    """An expired login or an outage does not stop a robot whose weights are on disk."""
    hub = serve({name: _FP16})
    hf_hub_download(_REPO, name, revision=_SHA)  # leaves no file list
    hub.listing_status = status
    require_pro_for_checkpoint(_SOURCE, what="second start")


def test_a_cache_without_a_file_list_is_not_taken_for_the_whole(serve: Serve) -> None:
    serve({"vae/model.safetensors": _FP16, "unet/model.safetensors": _INT8})
    hf_hub_download(_REPO, "vae/model.safetensors", revision=_SHA)  # leaves no file list
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(_SOURCE, what="second start")


def test_a_whole_cached_lora_is_checked_without_a_warning(
    serve: Serve, monkeypatch: pytest.MonkeyPatch, events_of: Any
) -> None:
    serve({"adapter_model.safetensors": _FP16, "config.json": b"{}", "README.md": b"card"})
    local_snapshot_dir(_REPO, revision=_SHA)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    events = events_of("openral_rskill.quantization_gate.log")
    require_pro_for_checkpoint(_SOURCE, what="second start")
    assert events == []


def test_a_pipeline_with_one_folder_cached_is_read_from_the_hub(serve: Serve) -> None:
    pipeline = {"vae/diffusion_pytorch_model.safetensors": _FP16, "unet/model.safetensors": _INT8}
    serve(pipeline)
    local_snapshot_dir(_REPO, revision=_SHA, allow_patterns=["vae/*"])
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(_SOURCE, what="pipeline")


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_float_weights_in_one_folder_do_not_hide_int8_in_another(serve: Serve, order: str) -> None:
    first, second = order[0], order[1]
    serve({f"{first}/model.safetensors": _INT8, f"{second}/model.safetensors": _FP16})
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(_SOURCE, what="two folders")


def test_only_the_loaded_folder_is_read(serve: Serve) -> None:
    hub = serve(
        {
            "used/diffusion_pytorch_model.safetensors": _FP16,
            "used/config.json": b"{}",
            "unused/diffusion_pytorch_model.safetensors": _INT8,
        }
    )
    require_pro_for_checkpoint(_SOURCE, what="one folder", subfolder="used")
    assert {name.partition("/")[0] for name in hub.asked} == {"used"}
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(_SOURCE, what="one folder", subfolder="unused")


def test_the_config_of_the_loaded_folder_is_read(serve: Serve) -> None:
    quantized = {"quantization_config": {"quant_method": "bitsandbytes"}}
    serve({"used/model.safetensors": _FP16, "used/config.json": json.dumps(quantized).encode()})
    with pytest.raises(ROSConfigError, match="bitsandbytes"):
        require_pro_for_checkpoint(_SOURCE, what="one folder", subfolder="used")


def _image_model_detector() -> Any:
    from openral_runner.backends.gstreamer.detector_factory import build_manifest_detector

    manifest = load_rskill_manifest("rskills/open-vision-banana-4b")
    assert manifest.detector is not None and manifest.detector.ovb is not None
    ovb = manifest.detector.ovb.model_copy(
        update={"transformer_subfolder": "transformer-0.1", "base_pipeline_uri": _SOURCE}
    )
    detector = manifest.detector.model_copy(update={"ovb": ovb})
    return build_manifest_detector(
        manifest.model_copy(update={"weights_uri": _SOURCE, "detector": detector})
    )[0]


@pytest.mark.parametrize("folder", ["transformer-0.1", "text_encoder", "vae"])
def test_the_image_model_detector_checks_the_folders_its_server_loads(
    serve: Serve, folder: str
) -> None:
    """The server never opens the other folders, so those do not refuse the load."""
    folders = ("transformer-0.1", "text_encoder", "vae")
    weights = {f"{name}/model.safetensors": _FP16 for name in folders}
    hub = serve(
        {**weights, "unused/model.safetensors": _INT8, f"{folder}/model.safetensors": _INT8}
    )
    detector = _image_model_detector()
    assert hub.asked == []
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        detector._ensure_ready()


@pytest.mark.parametrize(
    "header",
    [
        b'{"a":[broken',
        b'{"a":' + b"[" * 50_000,
        b'{"a":{"dtype":"I8","shape":5,"data_offsets":[0,1]}}',
    ],
    ids=["not-json", "nested-too-deeply", "shape-is-a-number"],
)
def test_a_malformed_header_on_the_hub_is_a_config_error(serve: Serve, header: bytes) -> None:
    serve({"model.safetensors": struct.pack("<Q", len(header)) + header + b"\0"})
    with pytest.raises(ROSConfigError, match="header"):
        require_pro_for_checkpoint(_SOURCE, what="malformed")


_INDEX = "model.safetensors.index.json"


def test_a_shard_with_an_odd_name_is_read_because_the_index_names_it(
    serve: Serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loader follows the index, so a name no convention knows is loaded all the same."""
    from openral_sim._quantization import resolve_weights_files

    index = json.dumps({"weight_map": {"a.weight": "part-a", "q.weight": "extra/b.bin"}}).encode()
    files = {_INDEX: index, "part-a": _FP16, "extra/b.bin": _INT8, "x-1.safetensors": _FP16}
    serve(files)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(_SOURCE, what="first start")
    loaded = resolve_weights_files(_REPO, revision=_SHA)
    assert [path.partition(f"{_SHA}/")[2] for path in loaded] == ["part-a", "extra/b.bin"]
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(_SOURCE, what="second start, offline")


def test_low_bit_files_no_loader_opens_do_not_refuse_the_float_load(serve: Serve) -> None:
    index = json.dumps({"weight_map": {"q.weight": "model-00001-of-00001.safetensors"}}).encode()
    serve(
        {
            _INDEX: index,
            "model-00001-of-00001.safetensors": _FP16,
            "model-00001-of-00002.safetensors": _INT8,
            "quantized/model.safetensors": _INT8,
        }
    )
    require_pro_for_checkpoint(_SOURCE, what="float shards beside an int8 copy")


_BACKENDS = (
    "sam3-locator",
    "omdet-turbo-locator",
    "locateanything-3b-nf4",
    "sam3-grasped-object-mask",
    "rskill-sam2_1-any-grasped_object_mask",
    "qwen35-4b-nf4",
    "robometer-4b",
    "topreward-qwen3vl-4b-nf4",
)


def _build(manifest: RSkillManifest) -> Any:
    from openral_runner.backends.gstreamer.detector_factory import build_manifest_detector
    from openral_runner.backends.gstreamer.qwen_scene_vlm import build_scene_vlm
    from openral_runner.backends.gstreamer.segmenter_factory import build_manifest_segmenter
    from openral_runner.backends.reward.robometer_reward import build_reward_monitor

    if manifest.kind == "detector":
        return build_manifest_detector(manifest)[0]
    if manifest.kind == "segmenter":
        return build_manifest_segmenter(manifest)
    return build_scene_vlm(manifest) if manifest.kind == "vlm" else build_reward_monitor(manifest)


@pytest.mark.parametrize("skill", _BACKENDS)
def test_a_backend_is_built_without_the_hub_and_refuses_where_it_opens_its_weights(
    serve: Serve, skill: str
) -> None:
    """No file of a gated repo is asked for until the weights are; then its answer counts."""
    hub = serve({"model.safetensors": _INT8, "config.json": b"{}"})
    hub.gated = True
    manifest = load_rskill_manifest(f"rskills/{skill}").model_copy(update={"weights_uri": _SOURCE})
    backend = _build(manifest)
    assert hub.asked == []
    with pytest.raises(ROSConfigError, match="hf auth login"):
        backend._ensure_ready()
    hub.gated = False
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        backend._ensure_ready()


_DETECTORS = ("sam3-locator", "omdet-turbo-locator", "locateanything-3b-nf4")


@pytest.mark.parametrize("skill", _DETECTORS)
def test_a_detector_repeats_a_refused_or_offline_weight_check_but_not_a_finished_one(
    serve: Serve, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, skill: str
) -> None:
    """The owner asks at start-up; each frame asked the Hub again while the load failed."""
    manifest = load_rskill_manifest(f"rskills/{skill}").model_copy(update={"weights_uri": _SOURCE})
    refused = _build(manifest)
    serve({"model.safetensors": _INT8, "config.json": b"{}"})
    for _ in range(2):
        with pytest.raises(ROSConfigError, match=r"q\.weight"):
            refused.check_weights()
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    allowed = _build(manifest)
    allowed.check_weights()  # nothing could be read, so nothing counts as checked
    hub = serve({"model.safetensors": _FP16, "config.json": b"{}"})
    allowed.check_weights()
    asked = list(hub.asked)
    assert asked
    allowed.check_weights()
    assert hub.asked == asked


@pytest.mark.parametrize("folder", ["transformer-0.1", "text_encoder", "vae"])
def test_the_image_model_detector_is_checked_only_when_all_its_folders_are(
    serve: Serve, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    """One folder was not in the cache of an offline robot; the check runs again online."""
    weights = {
        f"{name}/model.safetensors": _FP16 for name in ("transformer-0.1", "text_encoder", "vae")
    }
    serve({**weights, f"{folder}/model.safetensors": _INT8})
    for name in weights:
        if not name.startswith(folder):
            hf_hub_download(_REPO, name, revision=_SHA)
    local_snapshot_dir(_REPO, revision=_SHA, allow_patterns=["none"])  # caches the file list
    detector = _image_model_detector()
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    detector.check_weights()
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        detector.check_weights()


@pytest.mark.parametrize("weights", ["local://{folder}", "hf://lerobot/smolvla_libero@main"])
def test_the_image_model_detector_refuses_weights_its_server_cannot_open(
    tmp_path: Path, weights: str
) -> None:
    """The server takes a pinned Hub repo only; it died with "exited early (code 1)"."""
    manifest = load_rskill_manifest("rskills/open-vision-banana-4b")
    uri = weights.format(folder=tmp_path)
    with pytest.raises(ROSConfigError, match="only a pinned Hub repo"):
        _build(manifest.model_copy(update={"weights_uri": uri}))


@pytest.mark.parametrize("skill", [name for name in _BACKENDS if name != "locateanything-3b-nf4"])
def test_a_local_checkpoint_is_checked_and_loaded_not_the_source_repo(
    tmp_path: Path, skill: str
) -> None:
    """The check read the local folder while the detector and VLM loaded ``source_repo``."""
    manifest = load_rskill_manifest(f"rskills/{skill}")
    (tmp_path / "model.safetensors").write_bytes(_INT8)
    local = manifest.model_copy(update={"weights_uri": f"local://{tmp_path}"})
    backend = _build(local)
    assert backend._weights_source == str(tmp_path)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        backend._ensure_ready()


def test_a_local_checkpoint_that_brings_its_own_code_is_refused_not_swapped(tmp_path: Path) -> None:
    """It cannot be pinned; before, the detector loaded ``source_repo`` in its place."""
    manifest = load_rskill_manifest("rskills/locateanything-3b-nf4")
    with pytest.raises(ROSConfigError, match="immutable"):
        _build(manifest.model_copy(update={"weights_uri": f"local://{tmp_path}"}))


def test_a_bare_skill_name_is_not_taken_for_a_hub_repo(serve: Serve) -> None:
    """``smolvla-libero`` names the rSkill; the Hub's 401 or 404 for it says nothing."""
    from openral_core import VLASpec
    from openral_sim._quantization import resolve_quant_plan

    hub = serve({"model.safetensors": _FP16, "config.json": b"{}"})
    manifest = load_rskill_manifest("rskills/smolvla-libero")
    manifest = manifest.model_copy(update={"weights_uri": _SOURCE})
    spec = VLASpec(id="smolvla", weights_uri="smolvla-libero")
    resolve_quant_plan(spec, manifest)
    assert set(hub.asked) == {"model.safetensors", "config.json"}


def test_an_installed_skill_with_its_weights_is_checked_there_and_not_on_the_hub(
    serve: Serve, tmp_path: Path
) -> None:
    from openral_core import VLASpec
    from openral_sim._quantization import resolve_quant_plan

    hub = serve({"model.safetensors": _INT8})
    hub.gated = True
    manifest = load_rskill_manifest("rskills/smolvla-libero")
    manifest = manifest.model_copy(update={"weights_uri": _SOURCE})
    installed = tmp_path / "installed"
    installed.mkdir()
    (installed / "model.safetensors").write_bytes(_FP16)
    spec = VLASpec(id="smolvla", weights_uri=str(installed))
    resolve_quant_plan(spec, manifest)
    assert hub.asked == []
    (installed / "model.safetensors").write_bytes(_INT8)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        resolve_quant_plan(spec, manifest)


def test_the_checkpoint_an_adapter_opens_instead_is_the_one_checked(
    serve: Serve, tmp_path: Path
) -> None:
    """Some adapters load a machine-local directory or a ``model_id`` override."""
    from openral_core import VLASpec
    from openral_sim._quantization import resolve_quant_plan

    hub = serve({"model.safetensors": _INT8})
    (tmp_path / "model.safetensors").write_bytes(_FP16)
    manifest = load_rskill_manifest("rskills/smolvla-libero")
    manifest = manifest.model_copy(update={"weights_uri": f"local://{tmp_path}"})
    spec = VLASpec(id="smolvla", weights_uri="smolvla-libero")
    resolve_quant_plan(spec, manifest)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        resolve_quant_plan(spec, manifest, checkpoint=_SOURCE)
    assert "model.safetensors" in hub.asked


def test_a_diffusers_folder_is_read_as_diffusers_reads_it(serve: Serve) -> None:
    """Each loader opens its own weight file; the other one may be anything."""
    serve({"vae/model.safetensors": _FP16, "vae/diffusion_pytorch_model.safetensors": _INT8})
    require_pro_for_checkpoint(_SOURCE, what="transformers", subfolder="vae")
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(_SOURCE, what="diffusers", subfolder="vae", loader="diffusers")


def test_an_unreadable_file_of_another_loader_does_not_refuse_the_load(
    serve: Serve, tmp_path: Path
) -> None:
    files = {
        _INDEX: json.dumps({"weight_map": {"q.weight": "part.safetensors"}}).encode(),
        "part.safetensors": _FP16,
        "diffusion_pytorch_model.safetensors": b"not a weight file",
    }
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    require_pro_for_checkpoint(str(tmp_path), what="a folder")
    serve(files)
    require_pro_for_checkpoint(_SOURCE, what="the Hub")
