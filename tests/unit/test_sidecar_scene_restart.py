"""Another run's sidecar on the port is refused, and only its own run may end it.

``connect`` ended the process group recorded for the port, and started its own sidecar, when
the one that answered did not name what was asked for. With a fixed port and a branch in the
config that was a sidecar another run was working with: it named the branch, this run the
commit. A policy also ended an adopted sidecar when it closed. And a request went to whoever
had the port by then: ``close``, an observation or a step reached the sidecar of another run
that loaded the same, because nothing in it said which process it was meant for.

The first run and its sidecar are processes of their own.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from openral_core import RobotDescription, VLASpec
from openral_core.exceptions import ROSConfigError, ROSRuntimeError
from openral_sim._sidecar_common import listening_socket
from openral_sim.sidecar import _KILLER, SidecarClient, being_ended, wait_while_ended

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
        print("sidecar at work", flush=True)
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


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture(autouse=True)
def _own_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))  # where the launchers' records are
    records = tmp_path / ".cache" / "openral" / "sidecars"
    monkeypatch.setattr("openral_sim._sidecar_common._SIDECAR_REGISTRY_DIR", records)


@pytest.fixture
def first_run() -> Iterator[SimpleNamespace]:
    """A run with a sidecar: its process, the port and the sidecar's pid."""
    with _run(_free_port()) as run:
        yield run


@contextmanager
def _run(port: int, script: str = _FIRST_RUN) -> Iterator[SimpleNamespace]:
    run = subprocess.Popen(
        [sys.executable, "-c", script, str(port)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert run.stdout is not None and run.stdin is not None
    try:
        while not (line := run.stdout.readline()).startswith("started"):
            assert line, "the run ended"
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
    assert first_run.process.stdout.readline() == "sidecar at work\n"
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


def _client(port: int, *, launch: str = _SIDECAR, boot_timeout_s: float = 60.0) -> SidecarClient:
    """A run in this process that starts a sidecar of its own."""
    return SidecarClient(
        name="lingbot-v1",
        host="127.0.0.1",
        port=port,
        timeout_ms=30_000,
        boot_timeout_s=boot_timeout_s,
        launch_argv=[sys.executable, "-c", launch, str(port)],
        auto_spawn=True,
        expected_identity=dict(_BRANCH),
    )


#: The first run with a sidecar that ignores SIGTERM and is killed after 4 s, not 15.
_DEAF_SIDECAR = f"import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)\n{_SIDECAR}"
_FIRST_RUN_DEAF = _FIRST_RUN.replace(repr(_SIDECAR), repr(_DEAF_SIDECAR)).replace(
    "\nport = int(", "\nfrom openral_sim import sidecar\nsidecar._TERM_WAIT_S = 4.0\nport = int("
)


@pytest.mark.parametrize("family", ["ours", "rldx"])
def test_a_run_does_not_adopt_a_sidecar_that_is_being_ended(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It still answered, and was killed in the middle of the second run's work."""
    port = _free_port()
    with _run(port, _FIRST_RUN_DEAF) as first:
        first.process.terminate()
        first.process.wait(timeout=3)
        os.kill(first.sidecar, 0)  # it outlives its run
        assert being_ended(port)
        if family == "rldx":
            with pytest.raises(ROSConfigError, match="auto_spawn is disabled"):
                _rldx(port, "org/one", auto_spawn=False)
        else:
            second = _client(port)
            try:
                second.connect()
                assert second._is_own_child()
                assert "action" in second.call("get_action", {"observation": {"takes_s": 5.0}})
            finally:
                second.close()
        assert not being_ended(port)


def test_a_run_waits_until_the_ended_sidecar_has_left_the_port() -> None:
    """The shell that kills it is gone first; the next run then found the port still taken."""
    listens = (
        "import socket, time; server = socket.create_server(('127.0.0.1', 0)); "
        "print(server.getsockname()[1], flush=True); time.sleep(4)"
    )
    old = subprocess.Popen(
        [sys.executable, "-c", listens], stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    assert old.stdout is not None
    port = int(old.stdout.readline())
    # Named as ``_tell_to_end`` names it, but it ends 3 s before the old one does.
    killer = subprocess.Popen(["/bin/sh", "-c", "sleep 1; exit 0", _KILLER, "15", str(old.pid)])
    try:
        assert being_ended(port)
        wait_while_ended("127.0.0.1", port, name="lingbot-v1")
        assert killer.poll() is not None
        assert listening_socket(port) is None
    finally:
        for process in (old, killer):
            process.kill()
            process.wait(timeout=10)
        old.stdout.close()


def _kill(client: SidecarClient) -> None:
    """End the client's sidecar as the kernel does when memory runs out."""
    child = client._child
    assert child is not None
    os.kill(child.pid, signal.SIGKILL)
    child.wait(timeout=10)


@pytest.mark.parametrize("asked_before_the_end", [False, True])
def test_a_run_whose_own_sidecar_is_gone_leaves_the_one_that_took_the_port(
    asked_before_the_end: bool,
) -> None:
    """``close`` went to whoever answered on the port: another run's sidecar, same weights."""
    client = _client(_free_port())
    client.connect()
    _kill(client)
    with _run(client.port) as other:
        if asked_before_the_end:
            with pytest.raises(ROSConfigError, match="another process"):
                client.call("get_action", {"observation": {"takes_s": 0.0}})
        client.shutdown()
        _still_works(other, 0.0)


def test_a_run_whose_sidecar_came_second_leaves_the_first(tmp_path: Path) -> None:
    """Both runs start at once: the slower sidecar never gets the port, its run adopts."""
    started = tmp_path / "started"
    slow = f"import pathlib, time; pathlib.Path({str(started)!r}).touch(); time.sleep(120)"
    client = _client(_free_port(), launch=slow)
    connecting = threading.Thread(target=client.connect)
    connecting.start()
    while not started.exists():
        assert connecting.is_alive()
        time.sleep(0.05)
    with _run(client.port) as other:
        connecting.join(timeout=60)
        assert not connecting.is_alive()
        own = client._child
        assert own is not None and own.poll() is None
        client.shutdown()
        assert own.poll() is not None
        _still_works(other, 0.0)


def test_a_sidecar_replaced_between_two_requests_does_not_carry_one_out() -> None:
    """The first request after a pause was compared only once the new sidecar had answered."""
    client = _client(_free_port())
    client.connect()
    observation = {"observation": {"takes_s": 0.0}}
    assert client.call("get_action", observation)["action"].shape == (1, 14)
    _kill(client)
    with _run(client.port) as other:
        for _ in range(2):  # and it is not taken for the old one the next time
            with pytest.raises(ROSConfigError, match="another process"):
                client.call("get_action", observation)
        # The other run's own action is the first its sidecar was at work on.
        _still_works(other, 0.0)
        client.close()


@pytest.mark.parametrize("asked_before", [False, True])
def test_a_reset_goes_on_with_the_sidecar_that_replaced_the_old_one(asked_before: bool) -> None:
    """The next episode starts on it. Replaced during a pause, it refused the first reset too."""
    client = _client(_free_port())
    client.connect()
    _kill(client)
    with _run(client.port) as other:
        if asked_before:
            with pytest.raises(ROSConfigError, match="another process"):
                client.call("get_action", {"observation": {"takes_s": 0.0}})
        client.call("reset")
        reply = client.call("get_action", {"observation": {"takes_s": 0.0}})
        assert reply["action"].shape == (1, 14)
        assert other.process.stdout.readline() == "sidecar at work\n"  # that action
        client.shutdown()  # adopted: it stays
        _still_works(other, 0.0)


def test_a_reset_does_not_go_on_with_a_sidecar_that_loaded_something_else() -> None:
    client = _client(_free_port())
    client.connect()
    _kill(client)
    other = _client(client.port, launch=_SIDECAR.replace("org/lingbot", "org/another"))
    other.expected_identity = {**_BRANCH, "model": "org/another"}
    other.connect()
    try:
        for endpoint in ("reset", "reset", "get_action"):
            with pytest.raises(ROSConfigError, match=r"serves .*org/another"):
                client.call(endpoint)
        client.shutdown()
        assert other.call("ping")["ok"] is True
    finally:
        other.shutdown()


def test_after_a_reset_that_failed_a_new_sidecar_still_needs_one() -> None:
    """Else the next action comes from one that never began the episode."""
    client = _client(_free_port())
    client.timeout_ms = 3000
    client.connect()
    _kill(client)
    with pytest.raises(ROSRuntimeError, match="did not answer 'reset' within 3 s"):
        client.call("reset")  # nobody is there
    with _run(client.port) as other:
        with pytest.raises(ROSConfigError, match="another process"):
            client.call("get_action", {"observation": {"takes_s": 0.0}})
        client.call("reset")
        assert client.call("ping")["ok"] is True
        client.shutdown()
        _still_works(other, 0.0)


_ROOT = Path(__file__).parents[2]
_LINGBOT = _ROOT / "rskills" / "lingbot-vla-4b-robotwin"
#: The same sidecar with a policy whose reset fails.
_CANNOT_RESET = _SIDECAR.replace(
    "def reset(self, robo_name=None): ...",
    "def reset(self, robo_name=None): raise RuntimeError('no memory left')",
)


# reason for ``Any``: three classes without a common base; the tests also use what only RLDX's has.
def _adapter(name: str, client: SidecarClient) -> Any:
    spec = VLASpec(id=name, weights_uri=str(_LINGBOT))
    if name == "lingbot_vla":
        from openral_sim.policies.lingbot_vla2 import _LingBotVla2Adapter

        return _LingBotVla2Adapter(spec, "cpu", client, ("camera1", "camera2", "camera3"))
    if name == "xr1":
        from openral_sim.policies.xr1 import _XR1Adapter

        return _XR1Adapter(spec, "cpu", client, "robocasa365", (), 16, 1.0, False, None)
    from openral_sim import _sidecar_common
    from openral_sim.policies.rldx import _RLDXSidecarAdapter

    # It has a client of its own and finds a sidecar by its launcher's record.
    model = {"family": "rldx", "embodiment_tag": "GENERAL_EMBODIMENT", "quantization": "nf4"}
    _sidecar_common.write_sidecar_identity(port=client.port, model="org/rldx", **model)
    server = _sidecar_common.listening_socket(client.port)
    assert server is not None
    path = _sidecar_common.sidecar_identity_path(client.port)
    record = {**json.loads(path.read_text()), "pid": min(_sidecar_common.socket_owners(server))}
    path.write_text(json.dumps(record))
    return _RLDXSidecarAdapter(
        spec, client.host, client.port, 8, 256, 30_000, auto_spawn=False, model_id="org/rldx"
    )


@contextmanager
def _stopped(client: SidecarClient) -> Iterator[None]:
    """Its sidecar answers nothing meanwhile, as one that is busy past the timeout."""
    assert client._child is not None
    os.kill(client._child.pid, signal.SIGSTOP)
    try:
        yield
    finally:
        os.kill(client._child.pid, signal.SIGCONT)


@pytest.mark.parametrize("silent", [False, True])
@pytest.mark.parametrize("name", ["lingbot_vla", "xr1", "rldx"])
def test_an_adapter_says_that_its_sidecar_was_not_reset(name: str, silent: bool) -> None:
    """It went on, and the next actions came from the last episode's state."""
    client = _client(_free_port(), launch=_CANNOT_RESET)
    client.connect()
    try:
        adapter = _adapter(name, client)
        if not silent:
            with pytest.raises(ROSRuntimeError, match="sidecar error on 'reset'"):
                adapter.reset()
            return
        with _stopped(client):
            asks = adapter if name == "rldx" else client
            asks.timeout_ms = 500
            asks._init_socket()
            with pytest.raises(ROSRuntimeError, match="did not answer 'reset'"):
                adapter.reset()
    finally:
        client.shutdown()


#: The upstream RLDX server's protocol (``rldx/policy/server_client.py``) without a model.
_RLDX_SERVER = """
import sys, msgpack, zmq
sock = zmq.Context().socket(zmq.REP)
sock.bind(f"tcp://127.0.0.1:{sys.argv[1]}")
print("serving", flush=True)
while True:
    endpoint = msgpack.unpackb(sock.recv())["endpoint"]
    sock.send(msgpack.packb({"cleared_sessions": []} if endpoint == "reset" else {"status": "ok"}))
"""


def test_an_rldx_skill_goes_on_once_its_sidecar_answers_again() -> None:
    """One unanswered reset and every later goal of the loaded skill failed at once."""
    import zmq

    port = _free_port()
    server = subprocess.Popen(
        [sys.executable, "-c", _RLDX_SERVER, str(port)], stdout=subprocess.PIPE, text=True
    )
    assert server.stdout is not None and server.stdout.readline() == "serving\n"
    try:
        adapter = _adapter("rldx", _second_run(port))
        adapter.reset()
        adapter.timeout_ms = 500
        adapter._init_socket()
        os.kill(server.pid, signal.SIGSTOP)
        for _ in range(2):
            with pytest.raises(ROSRuntimeError, match=r"did not answer 'reset' \(Again"):
                adapter.reset()
        adapter._socket.setsockopt(zmq.RCVTIMEO, 30_000)  # a busy machine may be slow to answer
        os.kill(server.pid, signal.SIGCONT)
        adapter.reset()
        adapter.close()
    finally:
        server.kill()
        server.wait(timeout=10)
        server.stdout.close()


#: Another model's launcher: it waits, writes its record as every launcher does, and serves.
_ANOTHER_RLDX = f"""
import sys, time
sys.path[:0] = {sys.path!r}
from openral_sim._sidecar_common import write_sidecar_identity
import msgpack, zmq
port = int(sys.argv[1])
print("started", flush=True)
time.sleep(1.0)
write_sidecar_identity(
    port=port, family="rldx", model="org/another", embodiment_tag="GENERAL_EMBODIMENT",
    quantization="nf4",
)
sock = zmq.Context().socket(zmq.REP)
sock.bind(f"tcp://127.0.0.1:{{port}}")
while True:
    print(msgpack.unpackb(sock.recv())["endpoint"], flush=True)
    sock.send(msgpack.packb({{"cleared_sessions": []}}))
"""


def test_the_answer_of_a_model_that_took_the_port_while_a_request_waited_is_not_used() -> None:
    """The request waits for whoever binds the port next, and the reply names nobody."""
    port = _free_port()
    first = subprocess.Popen(
        [sys.executable, "-c", _RLDX_SERVER, str(port)], stdout=subprocess.PIPE, text=True
    )
    assert first.stdout is not None and first.stdout.readline() == "serving\n"
    another = None
    try:
        adapter = _adapter("rldx", _second_run(port))
        adapter.reset()
        first.kill()
        first.wait(timeout=10)
        another = subprocess.Popen(
            [sys.executable, "-c", _ANOTHER_RLDX, str(port)], stdout=subprocess.PIPE, text=True
        )
        assert another.stdout is not None and another.stdout.readline() == "started\n"
        for _ in range(2):  # the second one is not sent
            with pytest.raises(ROSConfigError, match="org/another"):
                adapter.reset()
        adapter.close()
        another.kill()
        assert another.stdout.read() == "reset\n"
    finally:
        for server in (first, another):
            if server is not None and server.stdout is not None:
                server.kill()
                server.wait(timeout=10)
                server.stdout.close()


_RLDX_UPSTREAM = """
import sys, time
import msgpack, zmq
time.sleep(float(sys.argv[2]))
sock = zmq.Context().socket(zmq.REP)
sock.bind(f"tcp://127.0.0.1:{sys.argv[1]}")
print("serving", flush=True)
while True:
    msgpack.unpackb(sock.recv())
    sock.send(msgpack.packb({"status": "ok"}))
"""

#: The end of ``run_sidecar`` with that server: it leaves the record and becomes the server.
_RLDX_LAUNCHER = f"""
import os, sys
from pathlib import Path
from types import SimpleNamespace
sys.path[:0] = {sys.path!r}
from openral_sim import _sidecar_common as common
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
server = [sys.executable, "-c", {_RLDX_UPSTREAM!r}, args["--port"], args.get("--loads-s", "120")]
# The clone and the environment come from the network.
common.ensure_uv = lambda: "uv"
common.ensure_source = lambda *_args: Path()
common.make_isolated_env = lambda _venv: dict(os.environ)
def _exec(_venv, _wrapper, env):
    print("recorded", flush=True)
    os.execvpe(server[0], server, env)
common.exec_server = _exec
common.run_sidecar(
    label="rldx", family="rldx", repo_url="", repo_sha="",
    args=SimpleNamespace(
        home=Path(), port=int(args["--port"]), model=args["--model"],
        embodiment_tag="GENERAL_EMBODIMENT", quantization="nf4",
    ),
    install_deps=lambda **_kw: Path(), make_wrapper=lambda **_kw: Path(),
)
"""


@contextmanager
def _launched(port: int, model: str, *, loads_s: float) -> Iterator[subprocess.Popen[str]]:
    words = ["--port", str(port), "--model", model, "--loads-s", str(loads_s)]
    run = subprocess.Popen(
        [sys.executable, "-c", _RLDX_LAUNCHER, *words], stdout=subprocess.PIPE, text=True
    )
    assert run.stdout is not None
    try:
        while run.stdout.readline() != "recorded\n":
            assert run.poll() is None
        yield run
    finally:
        run.kill()
        run.wait(timeout=10)
        run.stdout.close()


def _rldx(port: int, model: str, **options: Any) -> Any:
    from openral_sim.policies.rldx import _RLDXSidecarAdapter

    spec = VLASpec(id="rldx", weights_uri=str(_LINGBOT))
    return _RLDXSidecarAdapter(spec, "127.0.0.1", port, 8, 256, 10_000, model_id=model, **options)


def test_a_launcher_that_does_not_get_the_port_changes_nothing_for_the_run_that_has_it() -> None:
    """It leaves its record before its server loads. The running skill was stopped by it."""
    port = _free_port()
    with _launched(port, "org/one", loads_s=0) as one:
        assert one.stdout is not None and one.stdout.readline() == "serving\n"
        first = _rldx(port, "org/one", auto_spawn=False)
        first.reset()
        with _launched(port, "org/two", loads_s=120):
            first.reset()
            _rldx(port, "org/one", auto_spawn=False).close()
            # Whoever wants the other model must not get this one.
            with pytest.raises(ROSConfigError, match="org/two"):
                _rldx(port, "org/two", auto_spawn=False)
        first.reset()
        first.close()


@pytest.mark.parametrize("model", ["org/one", "org/two"])
def test_a_run_whose_boot_another_sidecar_answers_uses_it_only_with_its_own_model(
    model: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Both started for one port, the other one was loaded first, and ours wrote its record last."""
    script = tmp_path / "launcher.py"
    script.write_text(_RLDX_LAUNCHER)
    monkeypatch.setenv("OPENRAL_RLDX_SIDECAR_SCRIPT", str(script))
    # It clones the upstream server and builds its environment.
    monkeypatch.setattr("openral_sim._deps.ensure_backend_deps", lambda _group: None)
    port = _free_port()
    started: list[Any] = []
    popen = subprocess.Popen

    def _keep(*args: Any, **kwargs: Any) -> Any:
        started.append(popen(*args, **kwargs))
        return started[-1]

    with _launched(port, "org/one", loads_s=4.0) as one:
        monkeypatch.setattr("openral_sim.policies.rldx.subprocess.Popen", _keep)
        if model == "org/one":
            adapter = _rldx(port, model, boot_timeout_s=60.0)
            adapter.reset()
            adapter.close()
        else:
            with pytest.raises(ROSConfigError, match="org/two"):
                _rldx(port, model, boot_timeout_s=60.0)
        assert started[0].poll() is not None  # it can not get the port any more
        assert one.poll() is None


def test_the_record_of_a_process_that_is_not_on_the_port_says_nothing() -> None:
    """After a reboot its pid may be another program's, and the sidecar is the operator's."""
    from openral_sim import _sidecar_common

    port = _free_port()
    _sidecar_common.write_sidecar_identity(
        port=port, family="rldx", model="org/old", embodiment_tag="", quantization="nf4"
    )  # with our pid: a process that runs
    run = subprocess.Popen(
        [sys.executable, "-c", _RLDX_UPSTREAM, str(port), "0"], stdout=subprocess.PIPE, text=True
    )
    assert run.stdout is not None
    try:
        assert run.stdout.readline() == "serving\n"
        adapter = _rldx(port, "org/one", auto_spawn=False)
        adapter.reset()
        adapter.close()
    finally:
        run.kill()
        run.wait(timeout=10)
        run.stdout.close()


def _lingbot_skill(client: SidecarClient) -> Any:
    """The skill as the runner builds and activates it."""
    from openral_rskill.loader import load_rskill_manifest
    from openral_rskill_ros.rskill_runner_node import _make_policy_adapter_skill

    return _make_policy_adapter_skill(
        manifest=load_rskill_manifest(str(_LINGBOT)),
        adapter=_adapter("lingbot_vla", client),
        prompt="first goal",
        description=RobotDescription.from_yaml(
            str(_ROOT / "robots" / "aloha_agilex" / "robot.yaml")
        ),
    )


def test_a_goal_does_not_start_on_a_sidecar_that_was_not_reset() -> None:
    """The runner aborts a goal whose retarget raises, before anything moves."""
    client = _client(_free_port())
    client.connect()
    try:
        skill = _lingbot_skill(client)
        with _stopped(client):
            client.timeout_ms = 500
            client._init_socket()
            with pytest.raises(ROSRuntimeError, match="the episode is not started"):
                skill.set_goal_prompt("second goal")
            client.timeout_ms = 30_000
            client._init_socket()
        skill.set_goal_prompt("third goal")  # it answers again: no reload needed
    finally:
        client.shutdown()


def test_a_skill_whose_sidecar_cannot_reset_is_not_activated() -> None:
    client = _client(_free_port(), launch=_CANNOT_RESET)
    client.connect()
    try:
        with pytest.raises(ROSRuntimeError, match="no memory left"):
            _lingbot_skill(client)
    finally:
        client.shutdown()


def test_an_isaac_run_leaves_a_sidecar_that_it_met_at_a_reset() -> None:
    """It ends the scene it adopted when it started, which an earlier run kept open for it."""
    from openral_sim.backends.isaac_sim import _IsaacSimSidecar

    def close(client: SidecarClient) -> None:
        run = SimpleNamespace(_client=client, keep_alive=False)
        _IsaacSimSidecar.close(run)  # type: ignore[arg-type]  # reason: all that close uses

    client = _client(_free_port())
    client.connect()
    _kill(client)
    with _run(client.port) as other:
        client.call("reset")
        close(client)
        _still_works(other, 0.0)
        adopted = _client(client.port)
        adopted.connect()
        close(adopted)
        deadline = time.monotonic() + 10
        while adopted._is_port_busy():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        other.process.kill()  # it would wait for the answer of its own sidecar


def test_a_run_whose_own_sidecar_loaded_something_else_says_so() -> None:
    """The message blamed another run and sent the operator to look for its process."""
    client = _client(_free_port())
    client.expected_identity = {**_BRANCH, "variant": "v2"}
    with pytest.raises(ROSConfigError) as refused:
        client.connect()
    for part in ("'variant': 'v1'", "'variant': 'v2'", "this run has just started it"):
        assert part in str(refused.value)
    assert "Another run" not in str(refused.value)
    assert client._child is None
