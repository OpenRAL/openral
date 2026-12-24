"""Every reply of our sidecars names what it loaded (``openral_core.sidecar_identity``).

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
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

msgpack = pytest.importorskip("msgpack")
zmq = pytest.importorskip("zmq")

_TOOLS = Path(__file__).parents[2] / "tools"
_SCENE = SimpleNamespace(action_dim=8, close=lambda: None)
_XR1 = {"model": "org/a@1", "profile": "robocasa365", "quantization": "none"}
_BEHAVIOR = {
    "scene": "behavior",
    "task": "t",
    "instance_index": 3,
    "mode": "eval",
    "max_steps": 9,
    "env_wrapper": "w",
}
_GROOT = {"task": "t", "quantization": "none", "control_mode": "receding"}
_ACTOR = {"model": "3d_diffuser_actor", "checkpoint": "/c.pth", "task": "t", "variation": 1}
_LINGBOT = {"model": "org/a@1", "robo_name": "r", "variant": "v2", "quantization": "none"}


def _module(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_identity_test", _TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        pytest.skip(f"{name} runs in a venv of its own: {exc}")
    return module


def _replies(serve: Callable[[int], object], requests: list[dict[str, Any]]) -> list[Any]:
    """What ``serve`` answers; the last request ends it."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    server = threading.Thread(target=serve, args=(port,), daemon=True)
    server.start()
    client = zmq.Context.instance().socket(zmq.REQ)
    client.setsockopt(zmq.RCVTIMEO, 20_000)
    client.connect(f"tcp://127.0.0.1:{port}")
    replies = []
    try:
        for request in requests:
            client.send(msgpack.packb(request, use_bin_type=True))
            replies.append(msgpack.unpackb(client.recv(), raw=False))
    finally:
        client.close(linger=0)
    server.join(timeout=10)
    assert not server.is_alive()
    return replies


@pytest.mark.parametrize(
    ("name", "server", "options", "identity"),
    [
        ("_lingbot_vla2_server", None, {"identity": _LINGBOT}, _LINGBOT),
        ("_xr1_server", None, _XR1, _XR1),
        ("behavior_groot_sidecar", None, _GROOT, {"model": "behavior_groot", **_GROOT}),
        ("rlbench_3dda_sidecar", None, {"identity": _ACTOR}, _ACTOR),
        ("rlbench_sidecar", _SCENE, {"task": "t"}, {"task": "t", "layout": "rlbench"}),
        ("robotwin_sidecar", _SCENE, {"task": "t"}, {"task": "t", "env": "robotwin"}),
        ("behavior_scene_sidecar", _SCENE, {"args": _BEHAVIOR}, _BEHAVIOR),
    ],
)
def test_a_sidecar_of_the_simulator(
    name: str, server: Any, options: dict[str, Any], identity: dict[str, Any]
) -> None:
    module = _module(name)

    def serve(port: int) -> None:
        if "args" in options:
            args = argparse.Namespace(host="127.0.0.1", port=port, **options["args"])
            module._serve(server, args=args)
        else:
            module._serve(server, host="127.0.0.1", port=port, **options)

    asked = [{"endpoint": name, "data": {}} for name in ("ping", "step", "nonsense", "close")]
    replies = _replies(serve, asked)
    assert replies[0]["ok"] is True
    assert "error" in replies[1] and "error" in replies[2]
    assert [reply["identity"] for reply in replies] == [identity] * 4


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
    # Each lacks what the request needs, so the model is not reached.
    work = {"_locateanything_server": "detect", "_qwen_vlm_server": "query"}
    names = ("ping", work.get(name, "step"), "nonsense", "shutdown")
    replies = _replies(serve, [{field: name} for name in names])
    assert replies[0]["ok"] is True
    assert "error" in replies[1] and "error" in replies[2]
    assert [reply["identity"] for reply in replies] == [identity] * 4
