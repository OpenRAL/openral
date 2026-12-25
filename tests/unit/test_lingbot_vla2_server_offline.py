"""Checkpoint and Qwen resolution in ``tools/_lingbot_vla2_server.py``."""

from __future__ import annotations

import importlib.util
import json
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from huggingface_hub import constants
from openral_core import SceneSpec, SimEnvironment, TaskSpec, VLASpec

_PATH = Path(__file__).parents[2] / "tools" / "_lingbot_vla2_server.py"
_SPEC = importlib.util.spec_from_file_location("_lingbot_vla2_server_test", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

_REPO = "Qwen/Qwen3-VL-4B-Instruct"
_SKILL = Path(__file__).parents[2] / "rskills" / "lingbot-vla-4b-robotwin"
_SHA = "ebb281ec70b05090aa6165b016eac8ec08e71b17"


def test_offline_default_qwen_resolves_to_cached_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real huggingface_hub cache layout: refs/main -> snapshots/<sha>/.
    repo_dir = tmp_path / "models--Qwen--Qwen3-VL-4B-Instruct"
    snapshot = repo_dir / "snapshots" / _SHA
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(_SHA)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    for env in ("OPENRAL_QWEN3VL_PATH", "QWEN3VL_PATH"):
        monkeypatch.delenv(env, raising=False)

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert Path(_MODULE._resolve_qwen()) == snapshot

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    assert _MODULE._resolve_qwen() == _REPO


def _checkpoint(folder: Path, layout: str) -> set[str]:
    """Write one checkpoint layout of real safetensors files; return the names in it."""
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    if layout == "single":
        shards = {"a": "model.safetensors"}
    else:
        shards = {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}
    folder.mkdir()
    for key, name in shards.items():
        save_file({key: torch.zeros(2, 2, dtype=torch.float16)}, folder / name)
    if layout == "sharded":
        index = folder / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": shards}))
    return set(shards.values())


@pytest.mark.parametrize("layout", ["single", "sharded", "no index"])
def test_the_server_loads_the_files_the_quantization_check_reads(
    tmp_path: Path, layout: str
) -> None:
    # Upstream load_vla merges every *.safetensors in the folder; the check reads the
    # standard file or the shards the index names.
    import torch
    from openral_rskill.weight_files import checkpoint_weight_files
    from safetensors.torch import save_file

    folder = tmp_path / "ckpt"
    names = _checkpoint(folder, layout)

    def checked() -> set[str]:
        present = [path.name for path in folder.iterdir()]
        return set(checkpoint_weight_files(present, lambda name: (folder / name).read_bytes()))

    assert {path.name for path in _MODULE._weight_files(str(folder))} == names == checked()

    save_file({"a.weight": torch.zeros(2, 2, dtype=torch.int8)}, folder / "stale.safetensors")
    if layout == "no index":
        assert "stale.safetensors" in checked()
        assert "stale.safetensors" in {p.name for p in _MODULE._weight_files(str(folder))}
        return
    assert "stale.safetensors" not in checked()
    with pytest.raises(SystemExit, match=r"not part of the checkpoint: stale\.safetensors"):
        _MODULE._weight_files(str(folder))


def test_an_unreadable_shard_index_is_refused(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    with pytest.raises(SystemExit, match="cannot read"):
        _MODULE._weight_files(str(tmp_path))


@pytest.mark.parametrize(
    ("policy", "variable"),
    [("lingbot_vla2", "OPENRAL_LINGBOT_VLA2_CKPT"), ("lingbot_vla", "OPENRAL_LINGBOT_VLA_CKPT")],
)
def test_the_checkpoint_override_is_the_one_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str, variable: str
) -> None:
    """The server opens a ``*_CKPT`` folder in place of the model id; so does the check."""
    import torch
    from openral_core.exceptions import ROSConfigError
    from openral_rskill.quantization_gate import pro_quantization_installed
    from openral_sim.registry import POLICIES
    from safetensors.torch import save_file

    if pro_quantization_installed():
        pytest.skip("OpenRAL Pro loads int8 weights")
    good, packed = tmp_path / "good", tmp_path / "packed"
    _checkpoint(good, "single")
    packed.mkdir()
    save_file({"a.weight": torch.zeros(64, 64, dtype=torch.int8)}, packed / "model.safetensors")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(variable, "packed")
    loaded = Path(_MODULE._resolve_checkpoint(str(good), variable))
    # Absolute: the server changes directory before it loads.
    assert loaded.is_absolute()
    assert loaded.samefile(packed)

    # The check comes before the connect; no sidecar is spawned or listening here.
    monkeypatch.setenv(variable.replace("_CKPT", "_AUTO_SPAWN"), "0")
    monkeypatch.setenv(variable.replace("_CKPT", "_TIMEOUT_MS"), "200")
    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", "bf16")
    with pytest.raises(ROSConfigError, match="OpenRAL Pro quantization package"):
        POLICIES.get(policy)(_env(policy, str(good)))


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_for(port: int) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)


def _env(policy: str, model_id: str) -> SimEnvironment:
    return SimEnvironment(
        robot_id="aloha_agilex",
        scene=SceneSpec(id="robotwin", cameras=["camera1", "camera2", "camera3"]),
        task=TaskSpec(
            id="robotwin/beat_block_hammer",
            scene_id="robotwin",
            instruction="beat the block with the hammer",
            success_key="is_success",
            max_steps=10,
        ),
        vla=VLASpec(id=policy, weights_uri=str(_SKILL), extra={"model_id": model_id}),
    )


@pytest.mark.parametrize(
    ("policy", "variant", "prefix"),
    [
        ("lingbot_vla2", "v2", "OPENRAL_LINGBOT_VLA2"),
        ("lingbot_vla", "v1", "OPENRAL_LINGBOT_VLA"),
    ],
)
def test_a_running_sidecar_is_used_only_with_the_checkpoint_it_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str, variant: str, prefix: str
) -> None:
    """One started by hand with its own ``*_CKPT`` named the model id it had not opened."""
    pytest.importorskip("zmq")
    pytest.importorskip("msgpack")
    from openral_core.exceptions import ROSConfigError
    from openral_sim.registry import POLICIES

    wanted, other = tmp_path / "wanted", tmp_path / "other"
    _checkpoint(wanted, "single")
    _checkpoint(other, "single")
    # The model runs in the sidecar's own venv; a ping does not reach it.
    for name in ("_LingBotPolicy", "_LingBotV1Policy"):
        monkeypatch.setattr(_MODULE, name, lambda args, ckpt_dir: None)
    port = _free_port()
    settings = {"_PORT": str(port), "_AUTO_SPAWN": "0", "_TIMEOUT_MS": "5000"}
    for name, value in {**settings, "_CKPT": str(other)}.items():
        monkeypatch.setenv(prefix + name, value)
    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", "bf16")
    argv = ["--model", str(wanted), "--robo-name", "robotwin", "--port", str(port)]
    argv += ["--variant", variant, "--quantization", "none"]
    sidecar = threading.Thread(target=_MODULE.main, args=(argv,), daemon=True)
    sidecar.start()
    _wait_for(port)

    monkeypatch.delenv(f"{prefix}_CKPT")
    try:
        with pytest.raises(ROSConfigError, match=rf"serves .*{other}.*, not .*{wanted}"):
            POLICIES.get(policy)(_env(policy, str(wanted)))
    finally:
        monkeypatch.setenv(f"{prefix}_CKPT", str(other))
        adapter: Any = POLICIES.get(policy)(_env(policy, str(wanted)))
        adapter._client.call("close")
        sidecar.join(timeout=10)


@pytest.mark.parametrize("asked", ["org/lingbot", "hf://org/lingbot@main"])
def test_with_pro_a_checkpoint_without_a_commit_starts_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked: str
) -> None:
    """The server names the commit it opened. With OpenRAL Pro the client asked for the branch."""
    pytest.importorskip("zmq")
    pytest.importorskip("msgpack")
    from openral_sim.registry import POLICIES

    from tests.unit.fakes.fake_hub import fake_hub, use_hub

    _checkpoint(tmp_path / "files", "single")
    files = {p.name: p.read_bytes() for p in (tmp_path / "files").iterdir()}
    monkeypatch.setattr("openral_rskill.quantization_gate.pro_quantization_installed", lambda: True)
    monkeypatch.setattr(_MODULE, "_LingBotPolicy", lambda args, ckpt_dir: None)
    port = _free_port()
    settings = {"_PORT": str(port), "_AUTO_SPAWN": "0", "_TIMEOUT_MS": "5000"}
    for name, value in settings.items():
        monkeypatch.setenv(f"OPENRAL_LINGBOT_VLA2{name}", value)
    monkeypatch.delenv("OPENRAL_LINGBOT_VLA2_CKPT", raising=False)
    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", "bf16")
    with fake_hub("org/lingbot", _SHA, files) as served:
        use_hub(served.url, tmp_path / "hub", monkeypatch)
        argv = ["--model", asked, "--quantization", "none", "--port", str(port)]
        sidecar = threading.Thread(target=_MODULE.main, args=(argv,), daemon=True)
        sidecar.start()
        _wait_for(port)
        adapter: Any = POLICIES.get("lingbot_vla2")(_env("lingbot_vla2", asked))
        launch = adapter._client.launch_argv
        assert launch[launch.index("--model") + 1].endswith(f"org/lingbot@{_SHA}")
        adapter._client.call("close")
        sidecar.join(timeout=10)
    assert not sidecar.is_alive()


def test_the_server_names_the_commit_it_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Started by hand with a branch it named the branch, whatever that meant by then."""
    zmq = pytest.importorskip("zmq")
    msgpack = pytest.importorskip("msgpack")
    snapshot = tmp_path / "models--org--lingbot" / "snapshots" / _SHA
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    refs = tmp_path / "models--org--lingbot" / "refs"
    refs.mkdir()
    (refs / "main").write_text(_SHA)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.delenv("OPENRAL_LINGBOT_VLA2_CKPT", raising=False)
    opened: list[str] = []
    monkeypatch.setattr(_MODULE, "_LingBotPolicy", lambda args, ckpt_dir: opened.append(ckpt_dir))
    port = _free_port()
    argv = ["--model", "hf://org/lingbot@main", "--quantization", "none", "--port", str(port)]
    sidecar = threading.Thread(target=_MODULE.main, args=(argv,), daemon=True)
    sidecar.start()
    client = zmq.Context.instance().socket(zmq.REQ)
    client.setsockopt(zmq.RCVTIMEO, 10_000)
    client.connect(f"tcp://127.0.0.1:{port}")
    try:
        client.send(msgpack.packb({"endpoint": "ping"}))
        identity = msgpack.unpackb(client.recv())["identity"]
        client.send(msgpack.packb({"endpoint": "close", "instance": identity["instance"]}))
        assert msgpack.unpackb(client.recv())["ok"] is True
    finally:
        client.close(linger=0)
    sidecar.join(timeout=10)
    assert opened == [str(snapshot)]
    assert identity["model"] == f"org/lingbot@{_SHA}"
