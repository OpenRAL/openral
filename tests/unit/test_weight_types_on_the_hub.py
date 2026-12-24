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
from openral_core.exceptions import ROSConfigError
from openral_rskill import local_snapshot_dir
from openral_rskill.loader import load_rskill_manifest
from openral_rskill.quantization_gate import (
    manifest_checkpoints,
    pro_quantization_installed,
    require_pro_for_checkpoint,
)
from safetensors.numpy import save

from tests.unit.fakes.fake_hub import FakeHub, fake_hub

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
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    opened = []

    def start(files: Mapping[str, bytes]) -> FakeHub:
        context = fake_hub(_REPO, _SHA, files)
        hub = context.__enter__()
        opened.append(context)
        monkeypatch.setattr("huggingface_hub.constants.ENDPOINT", hub.url)
        monkeypatch.setattr(
            "huggingface_hub.constants.HUGGINGFACE_CO_URL_TEMPLATE",
            hub.url + "/{repo_id}/resolve/{revision}/{filename}",
        )
        close_session()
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


def test_the_image_model_detector_checks_the_folders_its_server_loads() -> None:
    manifest = load_rskill_manifest("rskills/open-vision-banana-4b")
    assert manifest.detector is not None
    assert manifest.detector.ovb is not None
    ovb = manifest.detector.ovb
    assert manifest_checkpoints(manifest, manifest.weights_uri) == [
        (manifest.weights_uri, ovb.transformer_subfolder),
        (ovb.base_pipeline_uri, "text_encoder"),
        (ovb.base_pipeline_uri, "vae"),
    ]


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
