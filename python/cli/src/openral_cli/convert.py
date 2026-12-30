"""Update an old ``robot.yaml``, deploy scene or ``rskill.yaml`` to the current format.

Edits the text line by line instead of rewriting the YAML, so comments, order and number
formatting stay. A line that no longer means anything is turned into a comment. The result
is parsed and compared with the original before it is returned: no other value may differ.
"""

from __future__ import annotations

import contextlib
import copy
import difflib
import os
import re
import reprlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from openral_core import RobotDescription, SafetyEnvelope, SensorSpec
from openral_core._safe_yaml import safe_load
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import (
    RETIRED_SAFETY_FIELDS,
    SHIPPED_IGNORED_KEYS,
    SHIPPED_REPLACED_VALUES,
    UNKNOWN_KEY_ERROR,
    RSkillManifest,
)
from pydantic import BaseModel, Field, ValidationError
from pydantic_core import ErrorDetails

__all__ = ["ConvertError", "Converted", "convert_file", "convert_text"]

_ROBOT_VERSION = "0.3"
_OLD_STALENESS = "staleness_limit_s"
_NEW_STALENESS = "joint_state_staleness_limit_s"


class ConvertError(ROSConfigError):
    """The file needs a decision only its author can make; nothing was changed.

    Example:
        >>> str(ConvertError("which limit did you mean?"))
        'which limit did you mean?'
    """


class Converted(BaseModel):
    """Result of one conversion.

    Attributes:
        text: The updated file.
        changes: What changed, one sentence each; empty when the file is current.
        remaining: Why the updated file still does not load or start; empty when it does.

    Example:
        >>> Converted(text="scene: {id: x}").changes
        []
    """

    text: str
    changes: list[str] = Field(default_factory=list)
    remaining: str = ""


class _SceneParts(BaseModel):
    """The blocks of a scene this command checks, the same in every scene tier."""

    safety: SafetyEnvelope | None = None
    sensors: list[SensorSpec] = []


#: Such a file loads, and ``rSkill.check_dispatchable`` then refuses to run the skill.
_ENVELOPE_REFUSED = (
    "the skill will not run. The safety kernel does not enforce a skill's own limits. "
    "Put them in the deploy scene's `safety` block, which it does enforce, and delete `envelope`."
)


def _child(node: yaml.Node | None, *keys: str | int) -> tuple[yaml.Node, yaml.Node] | None:
    """The key and value nodes at ``keys`` below ``node``; an ``int`` picks a list item."""
    found = None
    for key in keys:
        if isinstance(key, int):
            if not isinstance(node, yaml.SequenceNode) or key >= len(node.value):
                return None
            node = node.value[key]
            continue
        if not isinstance(node, yaml.MappingNode):
            return None
        found = next((pair for pair in node.value if pair[0].value == key), None)
        if found is None:
            return None
        node = found[1]
    return found


def _is_block(node: yaml.Node) -> bool:
    """A mapping written one entry per line, not as ``{...}``."""
    return isinstance(node, yaml.MappingNode) and not node.flow_style


class _Editor:
    """Line edits of one YAML text, collected first and applied together."""

    def __init__(self, text: str) -> None:
        self.lines = text.splitlines(keepends=True)
        self.newline = "\r\n" if "\r\n" in text else "\n"
        self._insert: dict[int, list[str]] = {}

    def comment_out(self, key: yaml.Node, value: yaml.Node, why: str) -> None:
        first, last = key.start_mark.line, value.end_mark.line
        if last > first and not self.lines[last : last + 1]:
            last = len(self.lines) - 1
        elif last > first and not self.lines[last][: value.end_mark.column].strip():
            last -= 1  # a block ends where the next token starts
        while last > first and re.match(r"\s*(#|$)", self.lines[last]):
            last -= 1
        column = key.start_mark.column
        for index in range(first, last + 1):
            line = self.lines[index]
            cut = min(column, len(line) - len(line.lstrip()))
            self.lines[index] = f"{line[:cut]}# {line[cut:]}"
        self.insert(first, f"{' ' * column}# {why}")

    def insert(self, before: int, line: str) -> None:
        self._insert.setdefault(before, []).append(line + self.newline)

    def replace(self, node: yaml.Node, new: str) -> None:
        line = self.lines[node.start_mark.line]
        self.lines[node.start_mark.line] = (
            line[: node.start_mark.column] + new + line[node.end_mark.column :]
        )

    def mark_empty(self, key: yaml.Node) -> None:
        """Give a mapping that lost its last entry an explicit ``{}``."""
        line, column = self.lines[key.start_mark.line], key.end_mark.column
        colon = line.index(":", column)
        self.lines[key.start_mark.line] = f"{line[: colon + 1]} {{}}{line[colon + 1 :]}"

    def text(self) -> str:
        return "".join(
            "".join(self._insert.get(index, [])) + line for index, line in enumerate(self.lines)
        )


def _kind(data: Mapping[str, Any]) -> str:
    if "joints" in data:
        return "robot"
    if "latency_budget" in data or "embodiment_tags" in data:
        return "rskill"
    if "scene" in data:
        return "scene"
    raise ConvertError("this is not a robot.yaml, a deploy scene or an rskill.yaml.")


def _refuse_unknown(kind: str, data: Mapping[str, Any], path: Path | None) -> None:
    """Stop on a key that is not a setting: only its author knows which one was meant."""
    found = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in _load_errors(kind, data, path)[1]
        if error["type"] == UNKNOWN_KEY_ERROR
    )
    if found:
        raise ConvertError(f"correct this by hand first: {found}")


def convert_text(text: str, *, path: Path | None = None) -> Converted:
    r"""Update one file's text; ``path`` is only used to resolve what sits beside the file.

    Raises:
        ConvertError: The file holds something only its author can decide, or is written
            in a way this cannot edit safely.

    Example:
        >>> scene = "scene: {id: x}\nsafety:\n  max_torque_nm: 5.0\n  e_stop_topic: /stop\n"
        >>> print(convert_text(scene).text)
        scene: {id: x}
        safety:
          max_torque_nm: 5.0
          # openral robot convert: never did anything, removed from the format.
          # e_stop_topic: /stop
        <BLANKLINE>
    """
    try:
        data = safe_load(text)
        root = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        raise ConvertError(f"not valid YAML: {exc}") from exc
    if not isinstance(data, dict) or root is None:
        raise ConvertError("the YAML root must be a mapping.")
    kind = _kind(data)
    block = "envelope" if kind == "rskill" else "safety"
    settings = data.get(block) or {}
    if not isinstance(settings, Mapping):
        raise ConvertError(f"`{block}` must be a mapping.")
    editor, expected = _Editor(text), copy.deepcopy(data)
    done = Converted(text=text)
    dead = [key for key in RETIRED_SAFETY_FIELDS if key in settings]
    header = _child(root, block)
    if kind == "rskill" and _drop_empty_envelope(root, editor, expected, done):
        dead = []
    if dead and (header is None or not _is_block(header[1])):
        raise ConvertError(f"remove {', '.join(dead)} by hand: `{block}` is on one line.")
    for name in dead:
        entry = _child(root, block, name)
        if entry is None:
            raise ConvertError(f"remove {name} by hand: it comes from a YAML merge (`<<`).")
        editor.comment_out(
            *entry, "openral robot convert: never did anything, removed from the format."
        )
        del expected[block][name]
        done.changes.append(f"{block}.{name}: commented out; it never did anything.")
    if kind == "robot":
        _drop_ignored_keys(root, editor, expected, done)
        _replace_values(root, editor, expected, done)
        _convert_robot(data, root, editor, expected, done)
    _refuse_unknown(kind, expected, path)
    if dead and header is not None and not expected[block]:
        editor.mark_empty(header[0])

    done.text = editor.text()
    try:
        result = safe_load(done.text)
    except yaml.YAMLError as exc:
        raise ConvertError(f"cannot edit this layout safely; edit it by hand: {exc}") from exc
    if not _same(result, expected, set()):
        raise ConvertError("cannot edit this layout safely; edit it by hand.")
    done.remaining = _load_errors(kind, expected, path)[0]
    if kind == "rskill" and expected.get(block):
        refused = f"envelope ({', '.join(expected[block])}): {_ENVELOPE_REFUSED}"
        done.remaining = "\n".join(filter(None, [done.remaining, refused]))
    return done


def _same(left: object, right: object, seen: set[tuple[int, int]]) -> bool:
    """``left == right`` for loaded YAML, with every pair of lists or mappings compared once.

    Aliases share their value. ``==`` follows each of them again, so a small file with nested
    ones takes for ever.
    """
    if not isinstance(left, (dict, list)) or type(left) is not type(right):
        return left == right
    if (id(left), id(right)) in seen:
        return True
    seen.add((id(left), id(right)))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k], seen) for k in left)
    assert isinstance(left, list) and isinstance(right, list)
    return len(left) == len(right) and all(
        _same(one, other, seen) for one, other in zip(left, right, strict=True)
    )


def _drop_empty_envelope(
    root: yaml.Node, editor: _Editor, expected: dict[str, Any], done: Converted
) -> bool:
    """Comment out a skill's ``envelope`` that holds no limit: an empty one refuses the skill."""
    header, limits = _child(root, "envelope"), expected.get("envelope")
    if limits is not None and not isinstance(limits, Mapping):
        raise ConvertError("`envelope` must be a mapping.")
    if header is None or limits is None or set(limits) - set(RETIRED_SAFETY_FIELDS):
        return False
    editor.comment_out(*header, "openral robot convert: it held no limit, removed.")
    del expected["envelope"]
    done.changes.append("envelope: commented out; it held no limit.")
    return True


def _drop_ignored_keys(
    root: yaml.Node, editor: _Editor, expected: dict[str, Any], done: Converted
) -> None:
    """Comment out the keys that shipped robot files held although nothing read them."""
    for block, ignored in SHIPPED_IGNORED_KEYS.items():
        entries = expected.get(block)
        several = isinstance(entries, list)
        items: list[Any] = entries if isinstance(entries, list) else [entries]
        for index, entry in enumerate(items):
            at: tuple[str | int, ...] = (block, index) if several else (block,)
            for name in [key for key in ignored if isinstance(entry, dict) and key in entry]:
                where = ".".join(str(part) for part in (*at, name))
                parent, found = _child(root, block), _child(root, *at, name)
                if (
                    found is None
                    or parent is None
                    or not isinstance(parent[1], yaml.CollectionNode)
                    or parent[1].flow_style
                ):
                    raise ConvertError(f"delete {where} by hand; it never did anything.")
                editor.comment_out(
                    *found, f"openral robot convert: never did anything; {ignored[name]}"
                )
                # Shortened as it is written: nested aliases would make the text endless.
                value = reprlib.repr(entry.pop(name))
                done.changes.append(
                    f"{where}: commented out (was {value}); it never did anything. "
                    f"For you to check: {ignored[name]}"
                )


def _replace_values(
    root: yaml.Node, editor: _Editor, expected: dict[str, Any], done: Converted
) -> None:
    """Write the new value where a shipped robot file held one that was replaced since."""
    for block, keys in SHIPPED_REPLACED_VALUES.items():
        for name, values in keys.items():
            entry, found = expected.get(block), _child(root, block, name)
            old = entry.get(name) if isinstance(entry, dict) else None
            if not isinstance(entry, dict) or not isinstance(old, str) or old not in values:
                continue
            if found is None:
                raise ConvertError(f"set {block}.{name} to {values[old]} by hand (was {old}).")
            editor.replace(found[1], f'"{values[old]}"')
            entry[name] = values[old]
            done.changes.append(f"{block}.{name}: {old} to {values[old]}, which replaced it.")


def _convert_robot(
    data: Mapping[str, Any],
    root: yaml.Node,
    editor: _Editor,
    expected: dict[str, Any],
    done: Converted,
) -> None:
    """Move the 0.1 staleness limit into ``safety`` and stamp the version."""
    stamp = _child(root, "schema_version")
    if stamp is None or str(data["schema_version"]) == _ROBOT_VERSION:
        return
    version = str(data["schema_version"])
    if version not in ("0.1", "0.2"):
        raise ConvertError(f"schema_version {version!r} is unknown to this OpenRAL.")
    defaults = ("hal", "parameters", "defaults")
    old = _child(root, *defaults, _OLD_STALENESS) if version == "0.1" else None
    if old is not None:
        header = _child(root, "safety")
        parent = _child(root, *defaults)
        if header is None or parent is None or not _is_block(header[1]) or not _is_block(parent[1]):
            raise ConvertError(
                f"move {'.'.join(defaults)}.{_OLD_STALENESS} to safety.{_NEW_STALENESS} by hand."
            )
        values = expected["hal"]["parameters"]["defaults"]
        limit = values.pop(_OLD_STALENESS)
        if expected["safety"].get(_NEW_STALENESS, limit) != limit:
            raise ConvertError(
                f"{'.'.join(defaults)}.{_OLD_STALENESS} is {limit} but safety.{_NEW_STALENESS} "
                f"is {expected['safety'][_NEW_STALENESS]}: keep the measured one by hand."
            )
        if _NEW_STALENESS not in expected["safety"]:
            editor.insert(
                header[0].start_mark.line + 1,
                f"{' ' * header[1].start_mark.column}{_NEW_STALENESS}: {old[1].value}",
            )
            expected["safety"][_NEW_STALENESS] = limit
        editor.comment_out(*old, f"openral robot convert: moved to safety.{_NEW_STALENESS}.")
        if not values:
            editor.mark_empty(parent[0])
        done.changes.append(
            f"{'.'.join(defaults)}.{_OLD_STALENESS}: moved to safety.{_NEW_STALENESS} ({limit})."
        )
    editor.replace(stamp[1], f'"{_ROBOT_VERSION}"')
    expected["schema_version"] = _ROBOT_VERSION
    done.changes.append(f"schema_version: {version} to {_ROBOT_VERSION}.")


def _load_errors(
    kind: str, data: Mapping[str, Any], path: Path | None
) -> tuple[str, list[ErrorDetails]]:
    """Why ``data`` does not load or start, empty when it does, and pydantic's details."""
    context = {"manifest_path": path} if path else None
    try:
        if kind == "robot":
            from openral_hal.resolver import (  # noqa: PLC0415  # reason: only for a robot file
                refuse_unknown_hal_defaults,
            )

            # A deploy refuses the driver settings this refuses. "sim": the file is only
            # converted here, so a driver that does not load on this computer is no error.
            robot = RobotDescription.model_validate(data, context=context)
            refuse_unknown_hal_defaults(robot, mode="sim")
        elif kind == "rskill":
            RSkillManifest.model_validate(data, context=context)
        else:  # the parts of a scene this command knows: any tier may be passed
            parts = {key: data[key] for key in ("safety", "sensors") if key in data}
            _SceneParts.model_validate(parts, context=context)
    except ValidationError as exc:
        return str(exc), exc.errors()
    except ROSConfigError as exc:
        return str(exc), []
    return "", []


def convert_file(path: Path, *, write: bool) -> tuple[Converted, str]:
    """Convert one file; returns the result and its unified diff.

    With ``write``, copies the original to ``<path>.bak`` first, which only the file's owner can
    read, and then writes the file in place, so its owner, its permissions, a link and a mount
    stay. When that fails, as on a full disk, the copy stays and the message names it.

    Raises:
        ConvertError: See ``convert_text``; also when ``<path>.bak`` already exists, when the
            file was changed meanwhile, or when writing it failed half way.
        OSError: The file cannot be read or may not be written to, or it cannot be copied.

    Example:
        >>> done, diff = convert_file(Path("robots/ur5e/robot.yaml"), write=False)
        >>> done.changes, done.remaining, diff
        ([], '', '')
    """
    original = path.read_bytes()
    try:
        text = original.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConvertError(f"not a UTF-8 text file: {exc}") from exc
    done = convert_text(text, path=path)
    diff = "".join(
        difflib.unified_diff(
            text.splitlines(keepends=True),
            done.text.splitlines(keepends=True),
            str(path),
            f"{path} (converted)",
        )
    )
    if write and done.changes:
        with path.open("r+b", buffering=0) as file:  # raises if it may not be written to
            _write_in_place(file.fileno(), original, done.text.encode("utf-8"), path)
    return done, diff


def _write_in_place(fd: int, original: bytes, content: bytes, path: Path) -> None:
    """Write ``content`` over ``original`` in ``fd``, open at ``path``, after a copy of it."""
    changed = ConvertError("the file was changed meanwhile; nothing was written, run it again.")
    if os.pread(fd, len(original) + 1, 0) != original:
        raise changed  # before the copy: its owner is to get only what stands in their file
    backup = path.with_name(path.name + ".bak")
    try:
        _write_backup(backup, original, like=os.fstat(fd))
    except FileExistsError as exc:
        raise ConvertError(f"{backup} already exists; move it away first.") from exc
    # Last thing before the write, by path: an editor may have put a new file there.
    try:
        same = path.read_bytes() == original and os.path.samestat(path.stat(), os.fstat(fd))
    except OSError:
        same = False
    if not same:
        backup.unlink()
        raise changed
    try:
        _overwrite(fd, content)
    except OSError as exc:
        try:
            now = os.pread(fd, len(original) + len(content) + 1, 0)
            if not _is_partly_written(now, original, content):
                raise OSError("somebody saved the file since")  # keep what they wrote
            _overwrite(fd, original)
        except OSError:
            raise ConvertError(
                f"writing failed ({exc}); the file may be half written; the original is {backup}."
            ) from exc
        backup.unlink()  # a second run needs the name
        raise


def _is_partly_written(now: bytes, original: bytes, content: bytes) -> bool:
    """Whether ``now`` is ``original`` with only the first bytes of ``content`` written over it."""
    written = len(os.path.commonprefix([now, content]))
    return now[written:] == original[written:]


def _write_backup(path: Path, content: bytes, *, like: os.stat_result) -> None:
    """Create ``path`` for its owner alone: ``like``'s, as far as this process may say so."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        if os.geteuid() != like.st_uid:
            with contextlib.suppress(OSError):  # only root may, and not for an unmapped user
                os.fchown(fd, like.st_uid, -1)
        _overwrite(fd, content)
    except BaseException:
        path.unlink()
        raise
    finally:
        os.close(fd)


def _overwrite(fd: int, content: bytes) -> None:
    """Make ``content`` all that the open file ``fd`` holds."""
    os.lseek(fd, 0, os.SEEK_SET)
    left = memoryview(content)
    while left:
        left = left[os.write(fd, left) :]
    os.ftruncate(fd, len(content))
    os.fsync(fd)
