"""The Pro 8-bit rule when a proxy refuses the Hub.

The Hub client is the real one, pointed at a loopback proxy that answers 403. It raises
``httpx.ProxyError`` there, which is neither an ``OSError`` nor a ``HfHubHTTPError``, and
it does not fall back to its cache.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from huggingface_hub import ModelInfo
from openral_core.exceptions import ROSConfigError
from openral_rskill.hub_search import _fetch_one
from openral_rskill.quantization_gate import (
    pro_quantization_installed,
    require_pro_for_checkpoint,
)
from openral_sim._quantization import peek_safetensors_keys
from safetensors.numpy import save_file
from structlog.testing import capture_logs

from tests.unit.fakes.fake_refusing_proxy import refusing_proxy

pytestmark = pytest.mark.skipif(
    pro_quantization_installed(), reason="OpenRAL Pro is installed: 8-bit weights are allowed"
)

_REPO = "lerobot/smolvla_libero"
_SHA = "a24f1f3b0c5d4e6f7a8b9c0d1e2f3a4b5c6d7e8f"
_NF4 = {"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True}}


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An empty Hub cache in a process whose only way out is the refusing proxy."""
    from huggingface_hub import close_session

    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    for name in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    with refusing_proxy() as url:
        for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
            monkeypatch.setenv(name, url)
        close_session()  # the client reads the proxy variables when it is created
        yield tmp_path
        close_session()


def _snapshot(cache: Path) -> Path:
    """The cache folder of ``_REPO`` at ``_SHA``, with ``main`` pointing at it."""
    repo = cache / f"models--{_REPO.replace('/', '--')}"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(_SHA)
    snapshot = repo / "snapshots" / _SHA
    snapshot.mkdir(parents=True)
    return snapshot


@pytest.mark.parametrize("source", [f"hf://{_REPO}@{_SHA}", f"hf://{_REPO}", _REPO])
@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_cached_8_bit_weights_are_refused_by_their_stored_type(
    cache: Path, source: str, dtype: type
) -> None:
    """No ``config.json`` in the cache and no Hub: the weight file itself answers."""
    save_file({"q.weight": np.ones((8, 8), dtype)}, _snapshot(cache) / "model.safetensors")
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(source, what="test load")


@pytest.mark.parametrize("source", [f"hf://{_REPO}@{_SHA}", f"hf://{_REPO}"])
def test_cached_float_weights_still_load(cache: Path, source: str) -> None:
    save_file({"q.weight": np.ones((8, 8), np.float16)}, _snapshot(cache) / "model.safetensors")
    require_pro_for_checkpoint(source, what="test load")


def test_the_cached_config_of_an_unpinned_checkpoint_is_read(cache: Path) -> None:
    """The client asks the Hub first for a branch, so the refusal hid the cached file."""
    (_snapshot(cache) / "config.json").write_text(json.dumps(_NF4))
    with pytest.raises(ROSConfigError, match="bitsandbytes"):
        require_pro_for_checkpoint(f"hf://{_REPO}", what="test load")


@pytest.mark.parametrize("offline", [False, True], ids=["proxy-refuses", "HF_HUB_OFFLINE"])
def test_nothing_cached_is_logged_as_unchecked(
    cache: Path, monkeypatch: pytest.MonkeyPatch, offline: bool
) -> None:
    """There are no weights to load; the log says the check did not happen."""
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", offline)
    with capture_logs() as logs:
        require_pro_for_checkpoint(f"hf://{_REPO}@{_SHA}", what="test load")
    reasons = [e["reason"] for e in logs if e["event"] == "quantization.checkpoint_unchecked"]
    assert len(reasons) == 2, logs  # config.json, then the weight headers


def test_the_other_hub_readers_report_a_miss(cache: Path) -> None:
    """A search skips the repo and a key peek returns ``None``, as for any other outage."""
    model = ModelInfo(id=_REPO)  # type: ignore[no-untyped-call]  # reason: untyped upstream
    repo_id, manifest, _tags, reason = _fetch_one(model)
    assert (repo_id, manifest) == (_REPO, None)
    assert "403" in reason
    assert peek_safetensors_keys(_REPO, revision=_SHA) is None
