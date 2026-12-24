"""The files a HAL node writes for a composed scene: one per content, old ones pruned."""

from __future__ import annotations

import fcntl
import os
import threading
import time
from pathlib import Path

from openral_hal.lifecycle import _COMPOSED_SCENE_TTL_S, _write_composed_scene


def _age(path: Path) -> None:
    old = time.time() - _COMPOSED_SCENE_TTL_S - 60
    os.utime(path, (old, old))


def test_one_file_per_content_and_old_ones_are_pruned(tmp_path: Path) -> None:
    a = _write_composed_scene(tmp_path, "openarm", "<mujoco model='a'/>")
    other = _write_composed_scene(tmp_path, "ur5e", "<mujoco model='a'/>")
    for path in (a, other):
        _age(path)
    b = _write_composed_scene(tmp_path, "openarm", "<mujoco model='b'/>")
    assert not a.exists()
    assert other.exists()  # another robot's
    assert b.read_text() == "<mujoco model='b'/>"
    _age(b)
    assert _write_composed_scene(tmp_path, "openarm", "<mujoco model='b'/>") == b
    assert b.exists()  # written again, so not old
    assert [p.name for p in tmp_path.glob(".*.tmp")] == []


def test_pruning_and_writing_take_turns(tmp_path: Path) -> None:
    """A node that prunes cannot run between another's check and its write: both hold the lock."""
    scene = _write_composed_scene(tmp_path, "openarm", "<mujoco/>")
    _age(scene)
    with open(tmp_path / ".openarm_composed_scene.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pruner = threading.Thread(
            target=_write_composed_scene, args=(tmp_path, "openarm", "<mujoco model='b'/>")
        )
        pruner.start()
        pruner.join(0.5)
        assert pruner.is_alive()
        assert scene.exists()
        os.utime(scene)  # the other node writes the same scene again
    pruner.join(30)
    assert not pruner.is_alive()
    assert scene.exists()
