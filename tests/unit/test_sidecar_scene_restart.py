"""Another run's sidecar on the port is refused, and only its own run may end it.

``connect`` ended the process group recorded for the port, and started its own sidecar, when
the one that answered did not name what was asked for. With a fixed port and a branch in the
config that was a sidecar another run was working with: it named the branch, this run the
commit. A policy also ended an adopted sidecar when it closed.

The first run and its sidecar are processes of their own.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from openral_core.exceptions import ROSConfigError
from openral_sim.sidecar import SidecarClient

pytest.importorskip("zmq", reason="sidecar tests require the `sidecar-wire` group")
pytest.importorskip("msgpack", reason="sidecar tests require the `sidecar-wire` group")

_SERVER = Path(__file__).parents[2] / "tools" / "_lingbot_vla2_server.py"
_BRANCH = {"model": "org/lingbot", "variant": "v1"}
#: LingBot's own serve loop and the record its launcher leaves; only the model is missing.
_SIDECAR = f"""
import importlib.util, sys, time
sys.path[:0] = {sys.path!r}  # a sidecar gets no PYTHONPATH; this one has no venv of its own
import numpy as np
from openral_sim._sidecar_common import write_sidecar_identity
spec = importlib.util.spec_from_file_location("server", {str(_SERVER)!r})
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
class Policy:
    def reset(self, robo_name=None): ...
    def get_action(self, observation):
        time.sleep(observation["takes_s"])
        return np.zeros((1, 14), np.float32), ["arm"]
port = int(sys.argv[1])
write_sidecar_identity(
    port=port, family="lingbot_vla_v1", model="org/lingbot", embodiment_tag="", quantization="none"
)
server._serve(Policy(), host="127.0.0.1", port=port, identity={_BRANCH!r})
"""
#: Starts that sidecar and says so, then asks for an action that takes a while.
_FIRST_RUN = f"""
import sys
sys.path[:0] = {sys.path!r}
from openral_sim.sidecar import SidecarClient
port = int(sys.argv[1])
client = SidecarClient(
    name="lingbot-v1", host="127.0.0.1", port=port, timeout_ms=60000, boot_timeout_s=60.0,
    launch_argv=[sys.executable, "-c", {_SIDECAR!r}, str(port)], auto_spawn=True,
    expected_identity={_BRANCH!r},
)
client.connect()
print("started", client._child.pid, flush=True)
for takes_s in map(float, sys.stdin):
    reply = client.call("get_action", {{"observation": {{"takes_s": takes_s}}}})
    print("action", reply["action"].shape, flush=True)
client.shutdown()
"""


@pytest.fixture
def first_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """A run with a sidecar: its process, the port and the sidecar's pid."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    monkeypatch.setenv("HOME", str(tmp_path))  # where the launchers' records are
    records = tmp_path / ".cache" / "openral" / "sidecars"
    monkeypatch.setattr("openral_sim._sidecar_common._SIDECAR_REGISTRY_DIR", records)
    run = subprocess.Popen(
        [sys.executable, "-c", _FIRST_RUN, str(port)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert run.stdout is not None and run.stdin is not None
    try:
        while not (line := run.stdout.readline()).startswith("started"):
            assert line, "the first run ended"
        yield SimpleNamespace(process=run, port=port, sidecar=int(line.split()[1]))
    finally:
        run.stdin.close()
        run.wait(timeout=30)
        run.stdout.close()


def _second_run(port: int, *, auto_spawn: bool = True, **identity: str) -> SidecarClient:
    return SidecarClient(
        name="lingbot-v1",
        host="127.0.0.1",
        port=port,
        timeout_ms=30_000,
        boot_timeout_s=5.0,
        launch_argv=[sys.executable, "-c", "raise SystemExit(1)"],
        auto_spawn=auto_spawn,
        expected_identity={**_BRANCH, **identity},
    )


def _still_works(first_run: SimpleNamespace, takes_s: float | None = None) -> None:
    if takes_s is not None:
        first_run.process.stdin.write(f"{takes_s}\n")
        first_run.process.stdin.flush()
    assert "action" in first_run.process.stdout.readline()
    os.kill(first_run.sidecar, 0)


@pytest.mark.parametrize("auto_spawn", [True, False])
def test_another_runs_sidecar_is_refused_and_goes_on(
    first_run: SimpleNamespace, auto_spawn: bool
) -> None:
    first_run.process.stdin.write("3\n")  # in the middle of its work
    first_run.process.stdin.flush()
    time.sleep(1.0)
    commit = "org/lingbot@" + "a" * 40
    client = _second_run(first_run.port, auto_spawn=auto_spawn, model=commit)
    with pytest.raises(ROSConfigError) as refused:
        client.connect()
    client.close()
    _still_works(first_run)  # the action it was at
    _still_works(first_run, 0.0)  # and the next one
    for part in ("org/lingbot'", commit, "stop that one", "pick another port"):
        assert part in str(refused.value)


def test_a_run_that_adopted_a_sidecar_leaves_it_when_it_ends(first_run: SimpleNamespace) -> None:
    from openral_sim.backends.behavior import _BehaviorSidecar
    from openral_sim.backends.rlbench import _RLBenchSidecar
    from openral_sim.policies.behavior_groot import _BehaviorGrootAdapter
    from openral_sim.policies.lingbot_vla2 import _LingBotVla2Adapter
    from openral_sim.policies.rlbench_3dda import _Diffuser3DActorAdapter
    from openral_sim.policies.xr1 import _XR1Adapter
    from openral_sim.sidecar import SidecarSimRollout

    for adapter in (
        _LingBotVla2Adapter,
        _XR1Adapter,
        _BehaviorGrootAdapter,
        _Diffuser3DActorAdapter,
        _RLBenchSidecar,
        _BehaviorSidecar,
        SidecarSimRollout,
    ):
        client = _second_run(first_run.port)
        client.connect()
        adapter.close(SimpleNamespace(_client=client))  # type: ignore[arg-type]  # reason: all that close uses
        assert client._socket is None
        _still_works(first_run, 0.0)


def test_a_run_ends_the_sidecar_it_started(first_run: SimpleNamespace) -> None:
    first_run.process.stdin.close()
    first_run.process.wait(timeout=30)
    with pytest.raises(ProcessLookupError):
        os.kill(first_run.sidecar, 0)
