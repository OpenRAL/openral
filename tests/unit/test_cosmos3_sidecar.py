"""Unit tests for the Cosmos 3 reasoner sidecar boot helper.

Covers the pure, GPU-free logic: the ``vllm serve`` argv builder, the
platform defaults and the OpenRAL Pro serve-args seam, the Edge
diffusers-layout detector, and the flattened-reasoner-view materializer. These
are the pieces that got vLLM to actually load ``nvidia/Cosmos3-Edge`` on an
8 GB card (the diffusers subfolder layout is invisible to vLLM's weight loader
otherwise); see ``docs/reference/cosmos3-edge-reasoner.md``.

No mocks: the layout/view tests build a real on-disk fixture with real
safetensors shard files (empty is fine — only paths + the index matter) and
assert against the real filesystem result.

Run with:
    uv run pytest tests/unit/test_cosmos3_sidecar.py -v
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
from openral_core.exceptions import ROSConfigError

_SIDECAR = Path(__file__).resolve().parents[2] / "tools" / "cosmos3_reasoner_sidecar.py"
_spec = importlib.util.spec_from_file_location("cosmos3_reasoner_sidecar", _SIDECAR)
assert _spec is not None and _spec.loader is not None
sidecar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sidecar)


# ── build_serve_argv ───────────────────────────────────────────────────────────


def test_build_serve_argv_core_flags() -> None:
    argv = sidecar.build_serve_argv(
        vllm_bin=Path("/venv/bin/vllm"),
        model="/local/view",
        host="127.0.0.1",
        port=8901,
        tool_call_parser="hermes",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
    )
    assert argv[:3] == ["/venv/bin/vllm", "serve", "/local/view"]
    # Tool-calling is on (the reasoner sends tool_choice="required").
    assert "--enable-auto-tool-choice" in argv
    assert argv[argv.index("--tool-call-parser") + 1] == "hermes"
    assert argv[argv.index("--max-model-len") + 1] == "8192"
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.9"
    # enforce_eager=True → the flag is present (saves VRAM + startup on 8 GB).
    assert "--enforce-eager" in argv


def test_build_serve_argv_defaults_fit_an_8gb_card() -> None:
    """Both flags are what let an 8 GB card serve at all — each fixes a real OOM.

    Observed live on an otherwise idle RTX 5070 8 GB, after the model itself
    loaded at 4.66 GiB: vLLM's own ``max_num_seqs`` default of 256 exhausts the
    card warming the sampler ("CUDA out of memory occurred when warming up
    sampler with 256 dummy requests"), and left uncapped the profiler sizes the
    encoder cache for a max-resolution *video* (24300 tokens) and OOMs in the
    SigLIP2 tower. The reasoner has one request in flight at 0.2 Hz and sends at
    most one camera frame, so neither default describes this workload.
    """
    argv = sidecar.build_serve_argv(
        vllm_bin=Path("/venv/bin/vllm"),
        model="/local/view",
        host="127.0.0.1",
        port=8901,
        tool_call_parser="hermes",
        max_model_len=12288,
        gpu_memory_utilization=0.97,
        enforce_eager=True,
    )
    assert argv[argv.index("--max-num-seqs") + 1] == "4"
    limit = argv[argv.index("--limit-mm-per-prompt") + 1]
    assert json.loads(limit) == {"video": 0, "image": 1}


def test_build_serve_argv_limit_mm_can_be_disabled() -> None:
    """An empty string hands multimodal limits back to vLLM (bigger GPUs)."""
    argv = sidecar.build_serve_argv(
        vllm_bin=Path("/venv/bin/vllm"),
        model="/local/view",
        host="127.0.0.1",
        port=8901,
        tool_call_parser="hermes",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        limit_mm_per_prompt="",
    )
    assert "--limit-mm-per-prompt" not in argv


def test_build_serve_argv_no_enforce_eager_omits_flag() -> None:
    argv = sidecar.build_serve_argv(
        vllm_bin=Path("/venv/bin/vllm"),
        model="nvidia/Cosmos3-Nano",
        host="0.0.0.0",
        port=8000,
        tool_call_parser="hermes",
        max_model_len=32768,
        gpu_memory_utilization=0.85,
        enforce_eager=False,
    )
    assert "--enforce-eager" not in argv
    # No local view → no served-model-name override.
    assert "--served-model-name" not in argv


def test_build_serve_argv_kv_cache_dtype() -> None:
    """auto (default) sends no flag; fp8 (the 8 GB fit) sends it."""
    common = dict(
        vllm_bin=Path("/venv/bin/vllm"),
        model="/local/view",
        host="127.0.0.1",
        port=8901,
        tool_call_parser="hermes",
        max_model_len=8192,
        gpu_memory_utilization=0.95,
        enforce_eager=True,
    )
    assert "--kv-cache-dtype" not in sidecar.build_serve_argv(**common)
    argv = sidecar.build_serve_argv(**common, kv_cache_dtype="fp8")
    assert argv[argv.index("--kv-cache-dtype") + 1] == "fp8"


def test_build_serve_argv_served_model_name() -> None:
    argv = sidecar.build_serve_argv(
        vllm_bin=Path("/venv/bin/vllm"),
        model="/cache/Cosmos3-Edge-reasoner",
        host="127.0.0.1",
        port=8901,
        tool_call_parser="hermes",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        served_model_name="nvidia/Cosmos3-Edge",
    )
    assert argv[argv.index("--served-model-name") + 1] == "nvidia/Cosmos3-Edge"


def test_build_serve_argv_kv_bytes_and_extra_args() -> None:
    """Unset sends no KV-bytes flag; extra args are appended verbatim, last."""
    common = dict(
        vllm_bin=Path("/venv/bin/vllm"),
        model="nvidia/Cosmos3-Edge",
        host="127.0.0.1",
        port=8901,
        tool_call_parser="hermes",
        max_model_len=32768,
        gpu_memory_utilization=0.15,
        enforce_eager=False,
    )
    assert "--kv-cache-memory-bytes" not in sidecar.build_serve_argv(**common)
    argv = sidecar.build_serve_argv(**common, kv_cache_memory_bytes="4G", extra_args=["--x", "1"])
    assert argv[argv.index("--kv-cache-memory-bytes") + 1] == "4G"
    assert argv[-2:] == ["--x", "1"]


# ── serve_defaults ─────────────────────────────────────────────────────────────


def test_serve_defaults_off_jetson_are_unchanged() -> None:
    """A dGPU keeps the 8 GB-card sizing."""
    assert sidecar.serve_defaults(tegra=False) == {
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.90,
        "kv_cache_memory_bytes": None,
        "enforce_eager": True,
    }


def test_serve_defaults_on_jetson() -> None:
    """Unified memory: KV in bytes, utilization only gates start-up.

    On a Thor, 0.90 of the board is 110 GiB, which vLLM checks as free at
    start-up even with the KV cache sized in bytes — so it refuses to boot next
    to a resident VLA. Weights stay BF16: quantized serving is Pro's.
    """
    assert sidecar.serve_defaults(tegra=True) == {
        "max_model_len": 32768,
        "gpu_memory_utilization": 0.15,
        "kv_cache_memory_bytes": "4G",
        "enforce_eager": False,
    }


# ── pro_serve_args ─────────────────────────────────────────────────────────────


def test_pro_serve_args_without_pro_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("openral_rskill.backend_registry.entry_points", lambda group: ())
    assert sidecar.pro_serve_args(tegra=True) == []


def test_pro_serve_args_from_an_installed_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A real ``cosmos3_serving`` module's ``serve_args`` reaches the argv."""
    (tmp_path / "_cosmos3_serving_fixture.py").write_text(
        "def serve_args(*, tegra):\n    return ['--quantization', 'fp8'] if tegra else []\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    ep = EntryPoint(
        name="cosmos3_serving", value="_cosmos3_serving_fixture", group="openral.pro_modules"
    )
    monkeypatch.setattr("openral_rskill.backend_registry.entry_points", lambda group: (ep,))
    assert sidecar.pro_serve_args(tegra=True) == ["--quantization", "fp8"]
    assert sidecar.pro_serve_args(tegra=False) == []


def test_pro_serve_args_rejects_a_module_without_serve_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mis-registered module (here the real ``json``) is a config error, not a no-op."""
    ep = EntryPoint(name="cosmos3_serving", value="json", group="openral.pro_modules")
    monkeypatch.setattr("openral_rskill.backend_registry.entry_points", lambda group: (ep,))
    with pytest.raises(ROSConfigError, match="serve_args"):
        sidecar.pro_serve_args(tegra=True)


def test_pro_sees_the_credentials_that_the_installs_do_not(tmp_path: Path) -> None:
    """OpenRAL Pro checks its licence with them; pip and vLLM must not get them."""
    (tmp_path / "_cosmos3_env_fixture.py").write_text(
        "import atexit, os\n"
        "def serve_args(*, tegra):\n"
        "    print('pro sees', os.environ.get('OPENRAL_X_TOKEN'))\n"
        "    return []\n"
        "atexit.register(lambda: print('installs see', os.environ.get('OPENRAL_X_TOKEN')))\n"
    )
    dist = tmp_path / "cosmos3_env_fixture-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: cosmos3-env-fixture\nVersion: 1.0\n"
    )
    (dist / "entry_points.txt").write_text(
        "[openral.pro_modules]\ncosmos3_serving = _cosmos3_env_fixture\n"
    )
    run = subprocess.run(
        [sys.executable, str(_SIDECAR), "--home", str(tmp_path), "--venv", str(tmp_path / "none")],
        env={
            **os.environ,
            "OPENRAL_X_TOKEN": "t0ken",
            "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path]),
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode != 0  # the venv does not exist: it ends where the installs would start
    seen = [line for line in run.stdout.splitlines() if " see" in line and "pro_module" not in line]
    assert seen == ["pro sees t0ken", "installs see None"], run.stderr


# ── is_diffusers_reasoner_layout ───────────────────────────────────────────────


def _write_index(dir_: Path, weight_map: dict[str, str]) -> None:
    (dir_ / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map})
    )


def test_edge_layout_detected(tmp_path: Path) -> None:
    """Subfolder weight_map paths → Edge diffusers layout (needs a view)."""
    _write_index(
        tmp_path,
        {
            "embed_tokens.weight": "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            "lm_head.weight": "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        },
    )
    assert sidecar.is_diffusers_reasoner_layout(tmp_path) is True


def test_standard_layout_not_flagged(tmp_path: Path) -> None:
    """Bare top-level shard names (Nano/Super) → served as-is, no view."""
    _write_index(
        tmp_path,
        {"embed_tokens.weight": "model-00001-of-00002.safetensors"},
    )
    assert sidecar.is_diffusers_reasoner_layout(tmp_path) is False


def test_no_index_not_flagged(tmp_path: Path) -> None:
    assert sidecar.is_diffusers_reasoner_layout(tmp_path) is False


# ── materialize_reasoner_view ──────────────────────────────────────────────────


def test_materialize_reasoner_view(tmp_path: Path) -> None:
    """The view flattens subfolder shards to bare symlinks + a rewritten index."""
    snap = tmp_path / "snapshot"
    (snap / "transformer").mkdir(parents=True)
    (snap / "vision_encoder").mkdir(parents=True)
    # Real (empty) shard files at the subfolder paths the index references.
    (snap / "transformer/diffusion_pytorch_model-00001-of-00002.safetensors").write_bytes(b"")
    (snap / "transformer/diffusion_pytorch_model-00002-of-00002.safetensors").write_bytes(b"")
    (snap / "vision_encoder/model.safetensors").write_bytes(b"")
    _write_index(
        snap,
        {
            "embed_tokens.weight": "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            "layers.0.mlp.up_proj.weight": (
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors"
            ),
            "visual.patch_embed.proj.weight": "vision_encoder/model.safetensors",
        },
    )
    (snap / "config.json").write_text("{}")
    (snap / "tokenizer_config.json").write_text("{}")

    view = sidecar.materialize_reasoner_view(snap, tmp_path / "view")

    # Index weight_map is rewritten to bare basenames.
    idx = json.loads((view / "model.safetensors.index.json").read_text())
    assert set(idx["weight_map"].values()) == {
        "diffusion_pytorch_model-00001-of-00002.safetensors",
        "diffusion_pytorch_model-00002-of-00002.safetensors",
        "model.safetensors",
    }
    # Each bare shard name exists as a symlink resolving to the real file.
    for base in set(idx["weight_map"].values()):
        link = view / base
        assert link.is_symlink()
        assert link.resolve().is_file()
    # Config/tokenizer carried over.
    assert (view / "config.json").exists()
    assert (view / "tokenizer_config.json").exists()


def test_materialize_reasoner_view_idempotent(tmp_path: Path) -> None:
    """Re-running refreshes links without error (sentinel-free re-provision)."""
    snap = tmp_path / "snapshot"
    (snap / "transformer").mkdir(parents=True)
    (snap / "transformer/diffusion_pytorch_model-00001-of-00002.safetensors").write_bytes(b"")
    _write_index(
        snap,
        {"embed_tokens.weight": "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"},
    )
    dest = tmp_path / "view"
    sidecar.materialize_reasoner_view(snap, dest)
    # Second call must not raise on the already-present symlink.
    view = sidecar.materialize_reasoner_view(snap, dest)
    link = view / "diffusion_pytorch_model-00001-of-00002.safetensors"
    assert link.is_symlink()


# ── native-vs-fallback serving path (ADR-adjacent; see the module docstring) ───


def _edge_snapshot(tmp_path: Path) -> Path:
    """A real Edge-shaped snapshot dir: subfolder weight_map + shard files."""
    snapshot = tmp_path / "snapshot"
    (snapshot / "transformer").mkdir(parents=True)
    _write_index(
        snapshot,
        {
            "embed_tokens.weight": "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            "lm_head.weight": "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        },
    )
    for n in (1, 2):
        (
            snapshot / "transformer" / f"diffusion_pytorch_model-0000{n}-of-00002.safetensors"
        ).write_bytes(b"")
    (snapshot / "config.json").write_text("{}")
    return snapshot


def test_native_vllm_serves_the_snapshot_dir_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A vLLM with the native Edge model must NOT be handed the flat view.

    Observed on a Jetson AGX Thor with vLLM 0.28.0: the flattened view makes the
    native loader fail with "Cannot find any model weights"; the snapshot dir
    loads. The snapshot download itself is the network boundary, so that is the
    one thing substituted (CLAUDE.md §1.11) — the layout on disk is real.
    """
    snapshot = _edge_snapshot(tmp_path)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: str(snapshot))
    served, name = sidecar.resolve_served_model(
        "nvidia/Cosmos3-Edge", tmp_path / "home", native_edge=True
    )
    assert Path(served) == snapshot
    assert name == "nvidia/Cosmos3-Edge"
    assert not (tmp_path / "home").exists(), "no flattened view should be built"


def test_fallback_vllm_still_gets_the_flat_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the native model the flattened view is still required."""
    snapshot = _edge_snapshot(tmp_path)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: str(snapshot))
    home = tmp_path / "home"
    served, name = sidecar.resolve_served_model("nvidia/Cosmos3-Edge", home, native_edge=False)
    assert Path(served) == home / "Cosmos3-Edge-reasoner"
    assert name == "nvidia/Cosmos3-Edge"
    assert (Path(served) / "model.safetensors.index.json").is_file()


def test_native_probe_is_false_for_an_interpreter_without_vllm(tmp_path: Path) -> None:
    """The probe fails closed: no vLLM (or any error) selects the view path.

    Runs a real interpreter — this repo's own, which has no vllm — rather than
    substituting subprocess.
    """
    assert sidecar.vllm_has_native_edge_model(Path(sys.executable)) is False


def test_env_override_parses_and_rejects_typos(monkeypatch: pytest.MonkeyPatch) -> None:
    """``enabled`` (not a bool) must not silently read as false and drop ``--enforce-eager``."""
    env = "OPENRAL_COSMOS3_ENFORCE_EAGER"
    monkeypatch.delenv(env, raising=False)
    assert sidecar._env_override(env, bool) is None
    monkeypatch.setenv(env, "0")
    assert sidecar._env_override(env, bool) is False
    monkeypatch.setenv(env, "true")
    assert sidecar._env_override(env, bool) is True
    monkeypatch.setenv(env, "enabled")
    with pytest.raises(ROSConfigError, match=env):
        sidecar._env_override(env, bool)
