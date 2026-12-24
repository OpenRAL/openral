"""The files a checkpoint load opens, which the loader and the Pro 8-bit rule share."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from openral_core.exceptions import ROSConfigError
from openral_rskill.weight_files import checkpoint_weight_files
from openral_sim._quantization import resolve_weights_files

_SINGLE = "model.safetensors"
_INDEX = f"{_SINGLE}.index.json"
_DIFFUSERS = "diffusion_pytorch_model.safetensors"


def _index(*shards: str) -> bytes:
    return json.dumps({"weight_map": {f"t{i}": name for i, name in enumerate(shards)}}).encode()


@pytest.mark.parametrize(
    ("files", "folder", "loaded"),
    [
        ({_SINGLE: b"", "model.int8.safetensors": b"", "README.md": b""}, "", [_SINGLE]),
        ({_SINGLE: b"", f"quantized/{_SINGLE}": b""}, "", [_SINGLE]),
        ({_SINGLE: b"", f"quantized/{_SINGLE}": b""}, "quantized", [f"quantized/{_SINGLE}"]),
        ({_INDEX: _index("a", "sub/b.bin"), "c.safetensors": b""}, "", ["a", "sub/b.bin"]),
        ({_SINGLE: b"", _INDEX: _index("a")}, "", [_SINGLE]),
        ({_DIFFUSERS: b"", f"{_DIFFUSERS}.index.json": _index("a")}, "", ["a"]),
        (
            {_SINGLE: b"", "adapter_model.safetensors": b""},
            "",
            ["adapter_model.safetensors", _SINGLE],
        ),
        ({f"unet/{_DIFFUSERS}": b"", f"vae/{_SINGLE}": b""}, "", None),
        ({"goal/w-1.safetensors": b"", "adapter/x.safetensors": b""}, "", None),
        (
            {_SINGLE: b"", "config.json": b'{"transformers_weights": "q.safetensors"}'},
            "",
            [_SINGLE, "q.safetensors"],
        ),
    ],
    ids=[
        "variant-beside",
        "copy-in-a-child-folder",
        "the-child-folder-itself",
        "index-names-any-file",
        "single-file-before-index",
        "diffusers-index-before-single-file",
        "adapter",
        "pipeline",
        "unknown-layout",
        "named-by-the-config",
    ],
)
def test_the_files_of_each_layout(
    files: Mapping[str, bytes], folder: str, loaded: list[str] | None
) -> None:
    want = sorted(files) if loaded is None else loaded
    assert checkpoint_weight_files(files, files.get, folder) == want


@pytest.mark.parametrize("shard", ["../other/model.safetensors", "/etc/hostname"])
def test_an_index_that_leaves_the_checkpoint_is_refused(shard: str, tmp_path: Path) -> None:
    (tmp_path / _INDEX).write_bytes(_index(shard))
    with pytest.raises(ROSConfigError, match="outside the checkpoint"):
        checkpoint_weight_files([_INDEX], lambda name: (tmp_path / name).read_bytes())
    with pytest.raises(ROSConfigError, match="outside the checkpoint"):
        resolve_weights_files(str(tmp_path))
