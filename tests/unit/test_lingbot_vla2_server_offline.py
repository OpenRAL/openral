"""Checkpoint and Qwen resolution in ``tools/_lingbot_vla2_server.py``."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from huggingface_hub import constants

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
    from openral_core import SceneSpec, SimEnvironment, TaskSpec, VLASpec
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
    env_cfg = SimEnvironment(
        robot_id="aloha_agilex",
        scene=SceneSpec(id="robotwin", cameras=["camera1", "camera2", "camera3"]),
        task=TaskSpec(
            id="robotwin/beat_block_hammer",
            scene_id="robotwin",
            instruction="beat the block with the hammer",
            success_key="is_success",
            max_steps=10,
        ),
        vla=VLASpec(id=policy, weights_uri=str(_SKILL), extra={"model_id": str(good)}),
    )
    with pytest.raises(ROSConfigError, match="OpenRAL Pro quantization package"):
        POLICIES.get(policy)(env_cfg)
