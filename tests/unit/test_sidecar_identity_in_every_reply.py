"""Every reply of our sidecars names what it loaded (``openral_core.sidecar_identity``).

It names the process too, and a request meant for another one is refused before any of it is
done: a ``close`` ended the sidecar of another run, an observation went to it.

The real serve loops answer over real ZMQ sockets. What needs a GPU, a simulator or a venv of
its own (the model, the scene) is left out: the requests here do not get that far, and an
error reply has to say who sends it like any other.
"""

from __future__ import annotations

import argparse
import importlib.util
import socket
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from openral_core.exceptions import ROSConfigError
from openral_core.sidecar_identity import SIDECAR_INSTANCE_ENV, require_sidecar_identity

msgpack = pytest.importorskip("msgpack")
zmq = pytest.importorskip("zmq")

_TOOLS = Path(__file__).parents[2] / "tools"
_SCENE = SimpleNamespace(action_dim=8, close=lambda: None)
_ROBOT = SimpleNamespace(action_dim=8)
_WORLD = SimpleNamespace(robot=lambda _name: _ROBOT, sim_dt_per_tick_s=None)
_XR1 = {"model": "org/a@1", "profile": "robocasa365", "quantization": "none"}
_BEHAVIOR = {
    "scene": "behavior",
    "task": "t",
    "instance_index": 3,
    "mode": "eval",
    "max_steps": 9,
    "env_wrapper": "w",
}
_GROOT = {"checkpoint": "/c", "task": "t", "quantization": "none", "control_mode": "receding"}
_RLBENCH = {"task": "t", "layout": "rlbench", "rlbench_task": "open_drawer", "variation": 2}
_ROBOTWIN = {"env": "robotwin", "task": "t", "cameras": ["head_camera"], "obs_size": [240, 320]}
_ACTOR = {"model": "3d_diffuser_actor", "checkpoint": "/c.pth", "task": "t", "variation": 1}
_LINGBOT = {"model": "org/a@1", "robo_name": "r", "variant": "v2", "quantization": "none"}
_ISAAC = {
    "task": "t",
    "layout": "manifest",
    "environment": "",
    "spawn": [0.0],
    "robot": "r",
    "objects": "",
    "robot_spec_hash": "h",
    "launch_id": "l",
}
_INSTANCE = "5f0c"


@pytest.fixture(autouse=True)
def _given_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SIDECAR_INSTANCE_ENV, _INSTANCE)  # as ``SidecarClient`` gives its child


def test_a_reply_that_leaves_out_an_expected_key_is_refused() -> None:
    """One without a ``revision`` passed for a client that expects none."""
    named = {"model": "org/a", "revision": None, "instance": _INSTANCE}
    expected = {"model": "org/a", "revision": None}
    where = {"what": "test", "endpoint": "tcp://127.0.0.1"}
    assert require_sidecar_identity({"identity": named}, expected, **where) == _INSTANCE
    del named["revision"]
    with pytest.raises(ROSConfigError, match=r"serves \{'revision': '\(not named\)'\}"):
        require_sidecar_identity({"identity": named}, expected, **where)


def _module(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_identity_test", _TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        pytest.skip(f"{name} runs in a venv of its own: {exc}")
    return module


def _check(
    serve: Callable[[int], object], field: str, work: str, end: str, loaded: Mapping[str, object]
) -> None:
    """Asks for ``work`` and the ``end``, first of another process and then of ``serve``."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    server = threading.Thread(target=serve, args=(port,), daemon=True)
    server.start()
    client = zmq.Context.instance().socket(zmq.REQ)
    client.setsockopt(zmq.RCVTIMEO, 20_000)
    client.connect(f"tcp://127.0.0.1:{port}")

    def ask(name: str, **more: object) -> dict[str, object]:
        client.send(msgpack.packb({field: name, **more}, use_bin_type=True))
        reply: dict[str, object] = msgpack.unpackb(client.recv(), raw=False)
        assert reply["identity"] == {**loaded, "instance": _INSTANCE}
        return reply

    try:
        assert ask("ping")["ok"] is True
        for meant in ({}, {"instance": None}, {"instance": "another"}):
            for name in (work, end):
                assert ask(name, **meant)["error"] == "this request is for another sidecar"
        for name in (work, "nonsense"):  # it lacks what the work needs: no model is reached
            error = str(ask(name, instance=_INSTANCE)["error"])
            assert "another sidecar" not in error
        assert ask(end, instance=_INSTANCE)["ok"] is True
    finally:
        client.close(linger=0)
    server.join(timeout=10)
    assert not server.is_alive()


@pytest.mark.parametrize(
    ("name", "server", "options", "identity"),
    [
        ("_lingbot_vla2_server", None, {"identity": _LINGBOT}, _LINGBOT),
        ("_xr1_server", None, _XR1, _XR1),
        ("behavior_groot_sidecar", None, _GROOT, {"model": "behavior_groot", **_GROOT}),
        ("rlbench_3dda_sidecar", None, {"identity": _ACTOR}, _ACTOR),
        ("rlbench_sidecar", _SCENE, {"identity": _RLBENCH}, _RLBENCH),
        ("robotwin_sidecar", _SCENE, {"identity": _ROBOTWIN}, _ROBOTWIN),
        ("behavior_scene_sidecar", _SCENE, {"args": _BEHAVIOR}, _BEHAVIOR),
        ("isaac_sidecar", _WORLD, {"sim_app": None, **_ISAAC}, _ISAAC),
    ],
)
def test_a_sidecar_of_the_simulator(
    name: str, server: object, options: dict[str, object], identity: dict[str, object]
) -> None:
    module = _module(name)

    def serve(port: int) -> None:
        if isinstance(started_with := options.get("args"), dict):
            args = argparse.Namespace(host="127.0.0.1", port=port, **started_with)
            module._serve(server, args=args)
        else:
            module._serve(server, host="127.0.0.1", port=port, **options)

    work = "step" if server is not None else "get_action"
    _check(serve, "endpoint", work, "close", identity)


@pytest.mark.parametrize(
    ("name", "loader", "loaded", "arguments", "identity"),
    [
        (
            "_locateanything_server",
            "_load",
            (None, None, None),
            {"--model": "org/a@1"},
            {"model": "org/a@1", "quantization": "none"},
        ),
        (
            "_qwen_vlm_server",
            "_load",
            (None, None),
            {"--model": "org/a@1"},
            {"model": "org/a@1", "quantization": "none"},
        ),
        (
            "_ovb_server",
            "_load",
            None,
            {"--model": "org/a@1", "--subfolder": "s", "--base": "org/b@2"},
            {"model": "org/a@1", "subfolder": "s", "base": "org/b@2"},
        ),
        (
            "_internvla_n1_server",
            "_build_agent",
            None,
            {"--model": "org/a", "--revision": "1", "--quantization": "none"},
            {"family": "internvla_n1", "model": "org/a", "revision": "1", "quantization": "none"},
        ),
    ],
)
def test_a_sidecar_started_from_its_command_line(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    loader: str,
    loaded: object,
    arguments: dict[str, str],
    identity: dict[str, str],
) -> None:
    pytest.importorskip("torch")
    module = _module(name)
    monkeypatch.setattr(module, loader, lambda *_args: loaded)
    monkeypatch.chdir(tmp_path)  # InternVLA's changes the directory
    if name == "_internvla_n1_server":
        arguments = {**arguments, "--work-dir": str(tmp_path)}

    def serve(port: int) -> None:
        words = [word for pair in arguments.items() for word in pair]
        monkeypatch.setattr(sys, "argv", [name, *words, "--port", str(port)])
        module.main()

    field = "endpoint" if name == "_internvla_n1_server" else "op"
    work = {"_locateanything_server": "detect", "_qwen_vlm_server": "query"}
    work["_ovb_server"] = "generate"
    _check(serve, field, work.get(name, "step"), "shutdown", identity)
