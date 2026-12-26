"""Ending a sidecar during its boot ends what its launcher started, too.

A launcher builds its environment first (``git``, ``uv``), as children of its own. Only the
launcher was ended: the build went on without the launcher's lock, and the next run could build
in the same folder at the same time. Real launchers and real children, no doubles.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from openral_core import VLASpec
from openral_core.exceptions import ROSConfigError
from openral_sim import sidecar
from openral_sim.sidecar import SidecarClient

pytest.importorskip("zmq", reason="sidecar tests require the `sidecar-wire` group")

_LAUNCHER = """
import pathlib, subprocess, sys
build = subprocess.Popen(["sh", "-c", {command!r}])
pids = pathlib.Path({pids!r})
pids.with_suffix(".tmp").write_text(str(build.pid))
pids.with_suffix(".tmp").rename(pids)
{then}
"""
_BUILD = "exec sleep 120"
_STUBBORN_BUILD = "trap '' TERM; exec sleep 120"  # sleep inherits the ignored signal


def _runs(pid: int) -> bool:
    """Whether ``pid`` still does something; one that ended and nobody waited for does not."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


class _Boot:
    """A launcher script whose build is a ``sleep``."""

    def __init__(self, folder: Path) -> None:
        self.script = folder / "launcher.py"
        self._pids = folder / "build.pid"

    def write(self, command: str, then: str = "build.wait()") -> None:
        self.script.write_text(_LAUNCHER.format(command=command, pids=str(self._pids), then=then))

    def build_pid(self) -> int:
        deadline = time.monotonic() + 30.0
        while not self._pids.exists():
            assert time.monotonic() < deadline, "the launcher did not start"
            time.sleep(0.02)
        time.sleep(0.3)  # the shell has set its trap
        return int(self._pids.read_text())


@pytest.fixture
def boot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Boot]:
    monkeypatch.setattr(sidecar, "_TERM_WAIT_S", 2.0, raising=False)
    boot = _Boot(tmp_path)
    yield boot
    if boot._pids.exists() and _runs(pid := boot.build_pid()):
        os.kill(pid, signal.SIGKILL)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _client(boot: _Boot) -> SidecarClient:
    return SidecarClient(
        name="policy",
        host="127.0.0.1",
        port=_free_port(),
        timeout_ms=200,
        boot_timeout_s=30.0,
        launch_argv=[sys.executable, str(boot.script)],
        auto_spawn=True,
        expected_identity={"model": "asked"},
    )


def _start(
    family: str, boot: _Boot, monkeypatch: pytest.MonkeyPatch
) -> tuple[int, Callable[[], None]]:
    """Start the launcher as the client of ``family`` does: its pid, and what ends it."""
    if family == "shared":
        client = _client(boot)
        client._spawn()
        assert client._child is not None
        return client._child.pid, client.shutdown
    from openral_sim.policies.rldx import _RLDXSidecarAdapter

    monkeypatch.setenv("OPENRAL_RLDX_SIDECAR_SCRIPT", str(boot.script))
    adapter = _RLDXSidecarAdapter.__new__(_RLDXSidecarAdapter)  # its init waits for the boot
    adapter.spec = VLASpec(id="rldx", weights_uri="hf://org/asked")
    adapter.host, adapter.port, adapter.model_id = "127.0.0.1", _free_port(), "org/asked"
    adapter._spawn_sidecar()
    assert adapter._child is not None
    return adapter._child.pid, adapter.close


@pytest.mark.parametrize("command", [_BUILD, _STUBBORN_BUILD], ids=["build", "ignores_sigterm"])
@pytest.mark.parametrize("family", ["shared", "rldx"])
def test_ending_a_sidecar_during_its_boot_ends_the_build(
    family: str, command: str, boot: _Boot, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot.write(command)
    launcher, end = _start(family, boot, monkeypatch)
    build = boot.build_pid()
    assert _runs(launcher) and _runs(build)
    started = time.monotonic()
    end()
    assert not _runs(launcher) and not _runs(build)
    # Whoever goes on SIGTERM is not waited for any longer, also where PID 1 reaps no orphans.
    assert command == _STUBBORN_BUILD or time.monotonic() - started < 1.5
    end()  # again: nothing left to end


def test_the_build_of_a_launcher_that_failed_is_ended(boot: _Boot) -> None:
    boot.write(_BUILD, then="sys.exit(1)")
    client = _client(boot)
    with pytest.raises(ROSConfigError, match="exited with code 1"):
        client.connect()
    assert not _runs(boot.build_pid())


_RUN_TERM_WAIT_S = 6

#: A run that starts a sidecar's launcher and ends without closing it.
_RUN = """
import sys, time
sys.path[:0] = {path!r}
from openral_sim import sidecar
sidecar._TERM_WAIT_S = {term_wait_s}
if {family!r} == "shared":
    client = sidecar.SidecarClient(
        name="policy", host="127.0.0.1", port={port}, timeout_ms=200, boot_timeout_s=30.0,
        launch_argv=[sys.executable, {script!r}], auto_spawn=True,
    )
    client._spawn()
else:
    from openral_core import VLASpec
    from openral_sim.policies.rldx import _RLDXSidecarAdapter
    client = _RLDXSidecarAdapter.__new__(_RLDXSidecarAdapter)  # its init waits for the boot
    client.spec = VLASpec(id="rldx", weights_uri="hf://org/asked")
    client.host, client.port, client.model_id = "127.0.0.1", {port}, "org/asked"
    client._spawn_sidecar()
if {launcher_gone}:
    client._child.wait(timeout=30)
print("launcher", client._child.pid, flush=True)
sys.stdin.readline()
"""


@pytest.mark.parametrize("way", ["exit", "sigterm"])
@pytest.mark.parametrize(
    ("family", "command", "then"),
    [
        ("shared", _STUBBORN_BUILD, "build.wait()"),
        ("shared", _BUILD, "sys.exit(1)"),
        ("rldx", _BUILD, "build.wait()"),
    ],
    ids=["ignores_sigterm", "launcher_gone", "rldx"],
)
def test_a_run_that_ends_without_closing_a_sidecar_ends_its_build(
    way: str, family: str, command: str, then: str, boot: _Boot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENRAL_RLDX_SIDECAR_SCRIPT", str(boot.script))
    boot.write(command, then=then)
    code = _RUN.format(
        path=sys.path,
        term_wait_s=_RUN_TERM_WAIT_S,
        family=family,
        port=_free_port(),
        script=str(boot.script),
        launcher_gone=then != "build.wait()",
    )
    run = subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    launcher = 0
    try:
        assert run.stdout is not None and run.stdin is not None
        while not (line := run.stdout.readline()).startswith("launcher "):
            assert line, "the run ended"
        launcher = int(line.split()[1])
        build = boot.build_pid()
        assert _runs(build)
        if way == "sigterm":
            run.send_signal(signal.SIGTERM)
        else:
            run.stdin.write("\n")
            run.stdin.flush()
        asked = time.monotonic()
        assert run.wait(timeout=30) == (-signal.SIGTERM if way == "sigterm" else 0)
        # Whoever ends the run gives it a few seconds: it does not wait for its sidecars.
        assert time.monotonic() - asked < 0.6 * _RUN_TERM_WAIT_S
        deadline = asked + _RUN_TERM_WAIT_S + 10.0
        while _runs(launcher) or _runs(build):
            assert time.monotonic() < deadline, "the build goes on"
            time.sleep(0.1)
    finally:
        run.kill()
        run.wait(timeout=10)
        for pipe in (run.stdin, run.stdout):
            if pipe is not None:
                pipe.close()
        if launcher and _runs(launcher):
            os.kill(launcher, signal.SIGKILL)


def test_a_process_that_got_the_number_of_an_ended_launcher_is_left_alone(boot: _Boot) -> None:
    """A launcher that was waited for frees its pid once its group is empty."""
    boot.write(_BUILD, then="build.kill()")
    client = _client(boot)
    client._spawn()
    assert client._child is not None
    client._child.wait(timeout=30)
    other = subprocess.Popen(["sleep", "120"], start_new_session=True)
    try:
        client._child.pid = other.pid
        client.shutdown()
        assert other.poll() is None
    finally:
        other.kill()
        other.wait(timeout=10)
