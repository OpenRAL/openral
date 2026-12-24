"""``SidecarClient`` scene-aware restart on identity mismatch.

A sidecar is spawned detached (own session) and reused across runs by pinging
``host:port`` first. When a *different* scene reuses the port, the ping
identity is not the requested one: ``connect`` used to raise ``ROSConfigError``
("already serving a different scene") and the run died — the Isaac ``:5757``
collision seen in the scene×rSkill sweep, where the first scene's sidecar
lingered and every later scene failed. Now, with ``auto_spawn`` set, the stale
sidecar is reaped (via its recorded PID) and a fresh one spawned;
``auto_spawn=False`` keeps the explicit error (never restart a hand-launched
sidecar).

CLAUDE.md §1.11 — the only doubles are at the process/network boundary
(the sidecar's end of the socket, ``os.killpg``, the port probe), exactly the
seam this module is meant to isolate.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest
from openral_core.exceptions import ROSConfigError
from openral_sim.sidecar import SidecarClient


@pytest.fixture
def another_scene() -> Iterator[int]:
    """The port of a sidecar that serves another scene."""
    msgpack = pytest.importorskip("msgpack")
    zmq = pytest.importorskip("zmq")
    sock = zmq.Context.instance().socket(zmq.REP)
    port = sock.bind_to_random_port("tcp://127.0.0.1")
    stop = threading.Event()

    def serve() -> None:
        while not stop.is_set():
            if sock.poll(50):
                sock.recv()
                identity = {"task": "isaac_sim/lift_cube", "layout": "lift_cube"}
                sock.send(msgpack.packb({"ok": True, "identity": identity}))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield port
    stop.set()
    thread.join(timeout=5)
    sock.close(linger=0)


def _client(auto_spawn: bool, port: int = 59999) -> SidecarClient:
    return SidecarClient(
        name="isaac",
        host="127.0.0.1",
        port=port,
        timeout_ms=1000,
        boot_timeout_s=1.0,
        launch_argv=["python", "sidecar.py"],
        auto_spawn=auto_spawn,
        expected_identity={"task": "isaac_sim/bowl_plate", "layout": "bowl_plate"},
    )


def test_connect_restarts_stale_sidecar_on_mismatch(
    another_scene: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """auto_spawn + a wrong-scene sidecar → reap + respawn, not raise."""
    c = _client(auto_spawn=True, port=another_scene)
    reaped: list[str] = []
    spawned: list[bool] = []
    monkeypatch.setattr(c, "_reap_stale_sidecar", reaped.append)
    monkeypatch.setattr(c, "_spawn", lambda: spawned.append(True))
    monkeypatch.setattr(c, "_wait_for_boot", lambda: True)

    c.connect()

    assert reaped == [f"tcp://127.0.0.1:{another_scene}"], "stale sidecar not reaped"
    assert spawned == [True], "fresh sidecar not spawned after reap"


def test_connect_raises_on_mismatch_when_not_auto_spawn(another_scene: int) -> None:
    """auto_spawn=False keeps the explicit 'stop it / another port' error."""
    c = _client(auto_spawn=False, port=another_scene)
    with pytest.raises(ROSConfigError, match=r"serves .*lift_cube.*pick another port"):
        c.connect()


def test_connect_never_reaps_locally_for_a_remote_sidecar(
    another_scene: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remote peer's mismatched identity must not make us signal a local pid."""
    c = _client(auto_spawn=True, port=another_scene)
    monkeypatch.setattr("openral_sim.sidecar._is_loopback", lambda host: False)
    reaped: list[str] = []
    monkeypatch.setattr(c, "_reap_stale_sidecar", reaped.append)
    with pytest.raises(ROSConfigError, match="lift_cube"):
        c.connect()
    assert reaped == []


def test_reap_stale_kills_recorded_pid_and_returns_when_port_frees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import openral_sim.sidecar as sc

    monkeypatch.setattr(sc, "read_sidecar_identity", lambda port: {"pid": 4242})
    monkeypatch.setattr("openral_sim.sidecar.os.getpgid", lambda pid: pid)
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(
        "openral_sim.sidecar.os.killpg", lambda pgid, signum: killed.append((pgid, signum))
    )
    c = _client(auto_spawn=True)
    monkeypatch.setattr(c, "_is_port_busy", lambda: False)  # frees immediately

    c._reap_stale_sidecar("tcp://127.0.0.1:59999")

    assert killed and killed[0][0] == 4242


def test_reap_stale_raises_when_port_stays_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    import openral_sim.sidecar as sc

    class _Clock:
        def __init__(self) -> None:
            self.t = 0.0

        def __call__(self) -> float:
            self.t += 100.0
            return self.t

    monkeypatch.setattr(sc, "read_sidecar_identity", lambda port: {"pid": 4242})
    monkeypatch.setattr("openral_sim.sidecar.os.getpgid", lambda pid: pid)
    monkeypatch.setattr("openral_sim.sidecar.os.killpg", lambda *a: None)
    monkeypatch.setattr("openral_sim.sidecar.time.sleep", lambda *_a: None)
    monkeypatch.setattr("openral_sim.sidecar.time.monotonic", _Clock())
    c = _client(auto_spawn=True)
    monkeypatch.setattr(c, "_is_port_busy", lambda: True)  # never frees

    with pytest.raises(ROSConfigError, match="could not be reaped"):
        c._reap_stale_sidecar("tcp://127.0.0.1:59999")
