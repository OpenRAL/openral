"""Which weight files a checkpoint load opens: the one answer for the loader and the Pro check.

``openral_sim._quantization.resolve_weights_files`` (the streaming loader) and
``openral_rskill.quantization_gate`` (the ADR-0123 check) both ask here, so no file is
loaded unchecked and no unused file refuses a load.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterator
from pathlib import PurePosixPath
from typing import Any

from openral_core.exceptions import ROSConfigError

WEIGHTS_FILE = "model.safetensors"
"""The single-file transformers / lerobot checkpoint layout."""

_INDEX_SUFFIX = ".index.json"
_DIFFUSERS_FILE = "diffusion_pytorch_model.safetensors"
_ADAPTER_FILE = "adapter_model.safetensors"


def _join(folder: str, name: str) -> str:
    return f"{folder}/{name}" if folder else name


def _inside(folder: str, name: object, *, named_by: str) -> str:
    """``name`` in ``folder``; refused when it leads out of the checkpoint."""
    path = PurePosixPath(str(name))
    if path.is_absolute() or ".." in path.parts:
        raise ROSConfigError(f"{named_by}: weight file {str(name)!r} is outside the checkpoint")
    return _join(folder, path.as_posix())


def _shards(index: str, content: bytes, folder: str) -> list[str]:
    try:
        parsed: Any = json.loads(content)
    except (ValueError, RecursionError) as exc:
        raise ROSConfigError(f"{index}: cannot read the shard index: {exc}") from exc
    weight_map = parsed.get("weight_map") if isinstance(parsed, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ROSConfigError(f"{index}: no 'weight_map' to name the checkpoint shards")
    return [_inside(folder, name, named_by=index) for name in dict.fromkeys(weight_map.values())]


def standard_weight_files(
    exists: Callable[[str], bool],
    read: Callable[[str], bytes | None],
    folder: str = "",
    *,
    file: str = WEIGHTS_FILE,
) -> list[str]:
    """The files ``from_pretrained`` opens in ``folder``: ``file``, or the shards its index names.

    transformers and lerobot take the single file when both are there; diffusers takes the
    index. A shard may have any name.

    Args:
        exists: Whether the checkpoint has a file, by its path in the checkpoint.
        read: The content of a file, or ``None`` when it is not at hand: the index itself
            is returned then, in place of the shards it names.
        folder: Folder inside the checkpoint; ``""`` is its root.
        file: The single file's name.

    Returns:
        Paths in the checkpoint; empty when ``folder`` has neither layout.

    Raises:
        ROSConfigError: The index is unreadable, or names a file outside the checkpoint.

    Example:
        >>> index = b'{"weight_map": {"a": "part-1.safetensors", "b": "part-2.safetensors"}}'
        >>> files = {"model.safetensors.index.json": index}
        >>> standard_weight_files(files.__contains__, files.get)
        ['part-1.safetensors', 'part-2.safetensors']
    """
    whole = _join(folder, file)
    index = whole + _INDEX_SUFFIX
    for name in (index, whole) if file == _DIFFUSERS_FILE else (whole, index):
        if not exists(name):
            continue
        if name == whole:
            return [whole]
        content = read(index)
        return [index] if content is None else _shards(index, content, folder)
    return []


def _config_weight_files(
    present: Collection[str], read: Callable[[str], bytes | None], folder: str
) -> list[str]:
    """The file a ``config.json`` names itself (transformers' ``transformers_weights``)."""
    name = _join(folder, "config.json")
    content = read(name) if name in present else None
    if content is None:
        return []
    try:
        config: Any = json.loads(content)
    except (ValueError, RecursionError):
        return []  # no loader gets past it either
    named = config.get("transformers_weights") if isinstance(config, dict) else None
    if not named:
        return []
    path = _inside(folder, named, named_by=name)
    if not path.endswith(_INDEX_SUFFIX):
        return [path]
    index = read(path) if path in present else None
    return [path] if index is None else _shards(path, index, folder)


def _parents(folder: str) -> Iterator[str]:
    while folder:
        folder = folder.rpartition("/")[0]
        yield folder


def checkpoint_weight_files(
    files: Collection[str],
    read: Callable[[str], bytes | None],
    folder: str = "",
    *,
    guess: bool = True,
) -> list[str]:
    """Every ``.safetensors`` file a load of ``folder`` can open.

    The standard file or its shards, a LoRA adapter, and a file the ``config.json`` names.
    Child folders are read only when ``folder`` has none of these: a loader does not look
    there for a second copy. A folder with none of them has a loader of its own, so all
    its ``.safetensors`` files count.

    Args:
        files: Every file path in the checkpoint.
        read: As in :func:`standard_weight_files`.
        folder: The folder that is loaded; ``""`` is the whole checkpoint.
        guess: ``False`` leaves out the files no known layout names.

    Returns:
        Sorted paths in the checkpoint. A shard the index names is in it, present or not.

    Raises:
        ROSConfigError: As :func:`standard_weight_files`.

    Example:
        >>> files = ["model.safetensors", "model.int8.safetensors", "quantized/model.safetensors"]
        >>> checkpoint_weight_files(files, lambda name: None)
        ['model.safetensors']
    """
    present = frozenset(files)
    by_folder: dict[str, list[str]] = {}
    for path in present:
        if path.endswith((".safetensors", ".safetensors" + _INDEX_SUFFIX)) and (
            not folder or path.startswith(f"{folder}/")
        ):
            by_folder.setdefault(path.rpartition("/")[0], []).append(path)
    picked: set[str] = set()
    answered: set[str] = set()
    for current in sorted(by_folder, key=lambda name: (name.count("/") + bool(name), name)):
        if any(parent in answered for parent in _parents(current)):
            continue
        named = [
            path
            for file in (WEIGHTS_FILE, _DIFFUSERS_FILE)
            for path in standard_weight_files(present.__contains__, read, current, file=file)
        ]
        named += _config_weight_files(present, read, current)
        adapter = _join(current, _ADAPTER_FILE)
        if adapter in present:
            named.append(adapter)
        if named:
            answered.add(current)
            picked.update(named)
        elif guess:
            picked.update(p for p in by_folder[current] if p.endswith(".safetensors"))
    return sorted(picked)
