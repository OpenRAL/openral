"""The files a checkpoint load opens, which the loader and the Pro 8-bit rule share."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path

import pytest
from openral_core.exceptions import ROSConfigError
from openral_rskill.weight_files import checkpoint_weight_files, local_weight_files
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


def test_a_config_that_names_a_file_in_a_child_folder(tmp_path: Path) -> None:
    """transformers takes ``transformers_weights`` from the root config, wherever it points."""
    files = {
        "config.json": b'{"transformers_weights": "quantized/q.safetensors"}',
        f"quantized/{_SINGLE}": b"",
        "quantized/q.safetensors": b"",
    }
    named = "quantized/q.safetensors"
    assert named in checkpoint_weight_files(list(files), files.__getitem__)
    for name, content in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(content)
    assert named in local_weight_files(tmp_path)


def test_folders_that_share_linked_folders_are_walked_once(tmp_path: Path) -> None:
    """Two links per level made 2^40 paths out of 40 folders."""
    levels = 40
    for level in range(levels):
        (tmp_path / f"level{level}").mkdir()
        for name in ("a", "b"):
            (tmp_path / f"level{level}" / name).symlink_to(tmp_path / f"level{level + 1}")
    (tmp_path / f"level{levels}").mkdir()
    (tmp_path / f"level{levels}" / _SINGLE).write_bytes(b"")
    began = time.monotonic()
    found = local_weight_files(tmp_path / "level0")
    assert time.monotonic() - began < 5
    assert {Path(name).name for name in found} == {_SINGLE} and len(found) <= 2


def test_each_loader_reads_its_own_layout() -> None:
    files = {_SINGLE: b"", _DIFFUSERS: b""}
    assert checkpoint_weight_files(list(files), files.__getitem__) == [_SINGLE]
    assert checkpoint_weight_files(list(files), files.__getitem__, loader="diffusers") == [
        _DIFFUSERS
    ]
