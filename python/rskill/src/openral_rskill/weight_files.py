"""Which weight files a checkpoint load opens: the one answer for the loader and the Pro check.

``openral_sim._quantization.resolve_weights_files`` (the streaming loader) and
``openral_rskill.quantization_gate`` (the ADR-0123 check) both ask here, so the check reads
the ``.safetensors`` files a load opens and an unused file refuses no load. Not seen here: a
base model that only an ``adapter_config.json`` names (a manifest declares it as
``base_weights_uri``, which is checked), and pickled weights, which are only logged.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Collection
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from openral_core.exceptions import ROSConfigError

WEIGHTS_FILE = "model.safetensors"
"""The single-file transformers / lerobot checkpoint layout."""

_INDEX_SUFFIX = ".index.json"
_DIFFUSERS_FILE = "diffusion_pytorch_model.safetensors"
_ADAPTER_FILE = "adapter_model.safetensors"

Loader = Literal["transformers", "diffusers", "lerobot"]
"""Whose rule picks the files: lerobot opens the standard file or its shards and nothing else."""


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
    exists: Callable[[str], bool], read: Callable[[str], bytes | None], folder: str
) -> list[str]:
    """The file a ``config.json`` names itself (transformers' ``transformers_weights``)."""
    name = _join(folder, "config.json")
    content = read(name) if exists(name) else None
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
    index = read(path) if exists(path) else None
    return [path] if index is None else _shards(path, index, folder)


#: One folder of a checkpoint: the files in it and the folders in it, by path in the checkpoint.
_Listing = Callable[[str], tuple[list[str], list[str]]]


def _weight_files(
    listing: _Listing,
    exists: Callable[[str], bool],
    read: Callable[[str], bytes | None],
    folder: str,
    *,
    guess: bool,
    loader: Loader,
) -> list[str]:
    """Walk down from ``folder``, no further than the folders that say what a load opens."""
    layouts = (WEIGHTS_FILE, _DIFFUSERS_FILE)
    if loader == "diffusers":
        layouts = (_DIFFUSERS_FILE, WEIGHTS_FILE)
    picked: set[str] = set()
    queue = deque([folder])
    while queue:
        current = queue.popleft()
        named: list[str] = []
        for file in layouts:
            named = named or standard_weight_files(exists, read, current, file=file)
        if loader != "lerobot" or not named:
            named = named + _config_weight_files(exists, read, current)
            adapter = _join(current, _ADAPTER_FILE)
            if exists(adapter):
                named.append(adapter)
        picked.update(named)
        if named:
            continue
        files, folders = listing(current)
        if guess:
            picked.update(path for path in files if path.endswith(".safetensors"))
        queue.extend(sorted(folders))
    return sorted(picked)


def checkpoint_weight_files(
    files: Collection[str],
    read: Callable[[str], bytes | None],
    folder: str = "",
    *,
    guess: bool = True,
    loader: Loader = "transformers",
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
        loader: What loads the folder. Where it has both a transformers and a diffusers
            weight file, a loader opens its own and never the other; ``lerobot`` also leaves
            out an adapter and a config-named file beside the standard one.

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
    tree: dict[str, tuple[list[str], list[str]]] = {folder: ([], [])}
    for path in present:
        if folder and not path.startswith(f"{folder}/"):
            continue
        child, parent = path, path.rpartition("/")[0]
        is_new = parent not in tree
        tree.setdefault(parent, ([], []))[0].append(path)
        while is_new:
            child, parent = parent, parent.rpartition("/")[0]
            is_new = parent not in tree
            tree.setdefault(parent, ([], []))[1].append(child)
    return _weight_files(
        tree.__getitem__, present.__contains__, read, folder, guess=guess, loader=loader
    )


def local_weight_files(
    root: Path, folder: str = "", *, guess: bool = True, loader: Loader = "transformers"
) -> list[str]:
    """:func:`checkpoint_weight_files` of a checkpoint folder on disk, linked folders included.

    A folder that several links lead to is walked once, by its shortest path.

    Example:
        >>> import tempfile
        >>> root = Path(tempfile.mkdtemp())
        >>> _ = (root / "model.safetensors").write_bytes(b"")
        >>> local_weight_files(root)
        ['model.safetensors']
    """
    seen: set[Path] = set()

    def listing(current: str) -> tuple[list[str], list[str]]:
        files: list[str] = []
        folders: list[str] = []
        path = root / current
        real = path.resolve()
        if real not in seen and path.is_dir():
            seen.add(real)
            for entry in path.iterdir():
                if entry.is_dir():
                    folders.append(_join(current, entry.name))
                elif entry.is_file():
                    files.append(_join(current, entry.name))
        return files, folders

    def exists(name: str) -> bool:
        return (root / name).is_file()

    def read(name: str) -> bytes | None:
        return (root / name).read_bytes() if exists(name) else None

    return _weight_files(listing, exists, read, folder, guess=guess, loader=loader)
