"""``SidecarClient`` reaps the sidecars it spawned when ``openral`` exits.

Sidecars spawn detached (own session) so a terminal Ctrl-C during boot can't
kill them — but a hard-killed ``openral`` (SIGTERM from ``timeout`` /
orchestrator, or a crash before ``close()``) then leaks the sidecar, which
keeps holding GPU memory and its port. That leak broke later in-process runs
in the scene×rSkill sweep (a stale RLDX sidecar held ~6 GB). The client now
registers each spawned child for reaping at process exit (atexit + a chained,
main-thread-only SIGTERM handler).

What the reaper ends is in ``test_sidecar_launcher_group.py``, with real processes.

CLAUDE.md §1.11 — doubles only at the process boundary (``atexit.register``,
fake ``Popen``).
"""

from __future__ import annotations

import signal
import subprocess
import threading
from collections.abc import Iterator
from typing import Any

import openral_sim.sidecar as sc
import pytest
from openral_sim.sidecar import SidecarClient


class _FakeChild:
    """Minimal ``subprocess.Popen`` stand-in: just ``pid`` + ``poll``."""

    def __init__(self, pid: int, *, alive: bool = True) -> None:
        self.pid = pid
        self._alive = alive

    def poll(self) -> int | None:
        return None if self._alive else 0


@pytest.fixture(autouse=True)
def _isolate_reaper_state() -> Iterator[None]:
    """Save/restore the module-global reaper registry + install flag."""
    saved_children = list(sc._spawned_children)
    saved_installed = set(sc._exit_reaper_installed)
    sc._spawned_children.clear()
    sc._exit_reaper_installed.clear()
    try:
        yield
    finally:
        sc._spawned_children[:] = saved_children
        sc._exit_reaper_installed.clear()
        sc._exit_reaper_installed |= saved_installed


def test_register_spawned_child_tracks_and_installs_atexit(monkeypatch: pytest.MonkeyPatch) -> None:
    registered: list[Any] = []
    monkeypatch.setattr("openral_sim.sidecar.atexit.register", registered.append)
    handler = signal.getsignal(signal.SIGTERM)

    child = _FakeChild(333)
    # From a worker thread, as in a ROS callback: it cannot install a SIGTERM handler.
    worker = threading.Thread(target=sc._register_spawned_child, args=(child,))
    worker.start()
    worker.join(timeout=10)
    assert signal.getsignal(signal.SIGTERM) is handler

    spawned: list[object] = [*sc._spawned_children]
    assert child in spawned
    assert sc._reap_spawned_children in registered
    # Idempotent: a second registration does not re-install atexit.
    sc._register_spawned_child(_FakeChild(334))  # type: ignore[arg-type]
    assert registered.count(sc._reap_spawned_children) == 1


def test_terminate_child_deregisters_from_reaper() -> None:
    client = SidecarClient(
        name="rldx",
        host="127.0.0.1",
        port=40001,
        timeout_ms=1,
        boot_timeout_s=1.0,
        launch_argv=[],
        auto_spawn=True,
    )
    dead = subprocess.Popen(["true"], start_new_session=True)
    dead.wait(timeout=10)
    client._child = dead
    sc._spawned_children.append(dead)

    client._terminate_child()

    remaining: list[object] = [*sc._spawned_children]
    assert dead not in remaining
    assert client._child is None
