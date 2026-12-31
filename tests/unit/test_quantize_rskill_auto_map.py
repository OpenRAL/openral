"""Tests for the quantize_rskill ``auto_map`` completeness check.

A ``trust_remote_code`` rSkill whose ``auto_map`` references a ``*.py`` module
that did not make it into the quantized bundle fails ``from_pretrained`` at load
time in a production deploy ("<repo> does not appear to have a file named
<module>.py" — the molmoact2-libero-nf4 image/video_processing.py regression).
``_verify_auto_map_complete`` catches that at quantization time instead.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub import close_session
from huggingface_hub.errors import HfHubHTTPError

from tests.unit.fakes.fake_hub import use_hub
from tests.unit.fakes.fake_publish_hub import PublishHub, fake_publish_hub

REPO_ROOT = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location(
    "quantize_rskill", REPO_ROOT / "tools" / "quantize_rskill.py"
)
assert _spec is not None and _spec.loader is not None
quantize_rskill = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = quantize_rskill
_spec.loader.exec_module(quantize_rskill)


def _write(out_dir: Path, name: str, payload: dict[str, object]) -> None:
    (out_dir / name).write_text(json.dumps(payload))


def test_auto_map_modules_collects_from_all_configs(tmp_path: Path) -> None:
    # The molmoact2 shape: config.json names the model/config code; the
    # processor_config.json names the (image/video) processors — including a
    # [slow, fast] tuple and a None slot.
    _write(
        tmp_path,
        "config.json",
        {
            "auto_map": {
                "AutoConfig": "configuration_molmoact2.MolmoAct2Config",
                "AutoModelForCausalLM": "modeling_molmoact2.MolmoAct2ForConditionalGeneration",
            }
        },
    )
    _write(
        tmp_path,
        "processor_config.json",
        {
            "auto_map": {
                "AutoProcessor": "processing_molmoact2.MolmoAct2Processor",
                "AutoImageProcessor": [
                    "image_processing_molmoact2.Slow",
                    "image_processing_molmoact2.Fast",
                ],
                "AutoVideoProcessor": "video_processing_molmoact2.MolmoAct2VideoProcessor",
                "AutoFeatureExtractor": None,
            }
        },
    )
    assert quantize_rskill._auto_map_modules(tmp_path) == {
        "configuration_molmoact2.py",
        "modeling_molmoact2.py",
        "processing_molmoact2.py",
        "image_processing_molmoact2.py",
        "video_processing_molmoact2.py",
    }


def test_verify_raises_on_missing_auto_map_module(tmp_path: Path) -> None:
    # The exact molmoact2 regression: processor references video_processing but
    # the bundle only shipped processing_molmoact2.py.
    _write(
        tmp_path,
        "processor_config.json",
        {
            "auto_map": {
                "AutoProcessor": "processing_molmoact2.MolmoAct2Processor",
                "AutoVideoProcessor": "video_processing_molmoact2.MolmoAct2VideoProcessor",
            }
        },
    )
    (tmp_path / "processing_molmoact2.py").write_text("# present")
    with pytest.raises(RuntimeError, match=r"video_processing_molmoact2\.py"):
        quantize_rskill._verify_auto_map_complete(tmp_path)


def test_verify_passes_when_all_modules_present(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "processor_config.json",
        {
            "auto_map": {
                "AutoProcessor": "processing_molmoact2.MolmoAct2Processor",
                "AutoVideoProcessor": "video_processing_molmoact2.X",
            }
        },
    )
    for stem in ("processing_molmoact2", "video_processing_molmoact2"):
        (tmp_path / f"{stem}.py").write_text("# present")
    quantize_rskill._verify_auto_map_complete(tmp_path)  # must not raise


def test_verify_noop_when_no_auto_map(tmp_path: Path) -> None:
    # A plain (non-trust_remote_code) checkpoint has no auto_map → nothing to check.
    _write(tmp_path, "config.json", {"model_type": "smolvla"})
    quantize_rskill._verify_auto_map_complete(tmp_path)  # must not raise


def test_copy_source_config_refuses_a_link_out_of_the_checkpoint(tmp_path: Path) -> None:
    """A checkpoint symlink to a host file must never reach the uploaded bundle."""
    secret = tmp_path / "secret.txt"
    secret.write_text("operator-only")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _write(ckpt, "config.json", {"model_type": "x"})
    (ckpt / "README.md").symlink_to(secret)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="links outside the checkpoint"):
        quantize_rskill._copy_source_config(str(ckpt), out, loader="lerobot")
    assert not (out / "README.md").exists()


def test_copy_source_config_skips_weight_shards_linked_to_other_storage(tmp_path: Path) -> None:
    """Weight shards are never copied, so a shard symlinked elsewhere is not a refusal."""
    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "shard").write_bytes(b"weights")
    (storage / "notes.bin").write_bytes(b"other")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _write(ckpt, "config.json", {"model_type": "x"})
    (ckpt / "model-00001-of-00002.safetensors").symlink_to(storage / "shard")
    (ckpt / "model.safetensors").symlink_to(storage / "shard")
    (ckpt / "notes.bin").symlink_to(storage / "notes.bin")  # suffix never copied
    out = tmp_path / "out"
    out.mkdir()
    quantize_rskill._copy_source_config(str(ckpt), out, loader="lerobot")
    assert sorted(p.name for p in out.iterdir()) == ["config.json"]


def test_copy_source_config_follows_hf_cache_blob_links(tmp_path: Path) -> None:
    """An HF cache snapshot's links into its own ``blobs`` dir are copied as before."""
    repo = tmp_path / "models--org--x"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "abc123").write_text(json.dumps({"model_type": "x"}))
    snapshot = repo / "snapshots" / ("0" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").symlink_to(repo / "blobs" / "abc123")
    out = tmp_path / "out"
    out.mkdir()
    quantize_rskill._copy_source_config(str(snapshot), out, loader="lerobot")
    assert json.loads((out / "config.json").read_text()) == {"model_type": "x"}


@pytest.mark.parametrize(("license_id", "added"), [("gemma", True), ("apache-2.0", False)])
def test_a_quantized_gemma_model_carries_the_terms_and_notice(
    tmp_path: Path, license_id: str, added: bool
) -> None:
    source, out_dir = tmp_path / "source", tmp_path / "pack"
    source.mkdir()
    out_dir.mkdir()
    (source / "README.md").write_text(f"---\nlicense: {license_id}\n---\n\n# pi0.5\n")
    quantize_rskill._copy_source_config(str(source), out_dir, loader="lerobot")
    quantize_rskill._add_license_files(out_dir)
    assert (out_dir / "Notice.txt").exists() is added
    assert (out_dir / "LICENSE_GEMMA.txt").exists() is added


def test_a_new_pack_keeps_the_notice_its_target_repo_already_has(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("---\nlicense: gemma\n---\n")
    on_the_hub = {"Notice.txt": b"The author's own notice."}
    quantize_rskill._add_license_files(tmp_path, on_the_hub.get)
    notice = (tmp_path / "Notice.txt").read_bytes()
    assert notice.startswith(on_the_hub["Notice.txt"])
    assert b"Gemma Terms of Use" in notice


@pytest.mark.parametrize("family", ["pi0", "pi0_fast", "pi05"])
@pytest.mark.parametrize(
    "card",
    ["# pi\n", "---\nlicense: apache-2.0\n---\n", "---\nlicense: cc-by-nc-4.0\n---\n", None],
)
def test_a_quantized_pi_model_carries_the_gemma_terms_whatever_its_card_says(
    tmp_path: Path, card: str | None, family: str, capsys: pytest.CaptureFixture[str]
) -> None:
    source, out_dir = tmp_path / "source", tmp_path / "pack"
    source.mkdir()
    out_dir.mkdir()
    _write(source, "config.json", {"type": family})
    if card is not None:
        (source / "README.md").write_text(card)
    quantize_rskill._copy_source_config(str(source), out_dir, loader="lerobot")
    quantize_rskill._add_license_files(out_dir)
    assert (out_dir / "Notice.txt").exists()
    assert (out_dir / "LICENSE_GEMMA.txt").exists()
    warning = capsys.readouterr().out
    assert "WARNING" in warning and "stays non-commercial" in warning


@pytest.mark.parametrize("license_id", ["mit", "llama2"])
def test_a_quantized_openvla_model_is_llama2_whatever_its_card_says(
    tmp_path: Path, license_id: str, capsys: pytest.CaptureFixture[str], events_of: Any
) -> None:
    events = events_of("openral_cli._hf_publish.log")
    _write(tmp_path, "config.json", {"model_type": "openvla"})
    (tmp_path / "README.md").write_text(f"---\nlicense: {license_id}\n---\n")
    quantize_rskill._add_license_files(tmp_path)
    assert [e["license"] for e in events] == ["llama2"]
    assert ("WARNING" in capsys.readouterr().out) is (license_id == "mit")


def test_a_doubtful_source_stops_it_early_and_a_failed_upload_keeps_the_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both cost hours of work: the refusal came after it, and the pack was deleted."""
    source, repo = tmp_path / "source", "test/pack"
    source.mkdir()
    _write(source, "config.json", {})
    _write(source, "api_key.json", {})
    built = []

    def build(*args: object, **kwargs: object) -> tuple[torch.nn.Module, str]:
        built.append(args)
        return torch.nn.Linear(2, 2), "main"

    # Quantizing itself needs OpenRAL Pro and a GPU; everything after it is real.
    monkeypatch.setattr("openral_rskill.quantization_gate.require_pro_for_dtype", lambda *a, **k: 0)
    monkeypatch.setattr(quantize_rskill, "_build_policy_and_quantize", build)
    monkeypatch.setattr(quantize_rskill, "_resolve_policy_class", lambda name: torch.nn.Linear)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    argv = ["quantize_rskill", "--source", str(source), "--target", repo, "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    assert quantize_rskill.main() == 1
    assert "'api_key.json'" in capsys.readouterr().err
    assert built == []

    (source / "api_key.json").unlink()
    with fake_publish_hub(repo, PublishHub(private=False, refused_file="config.json")) as hub:
        use_hub(hub.url, tmp_path / "hub", monkeypatch)
        with pytest.raises(HfHubHTTPError):
            quantize_rskill.main()
        (pack,) = tmp_path.glob("openral-rskill-quant-*")
        assert (pack / "model.safetensors").is_file()
        assert f"staging dir kept: {pack}" in capsys.readouterr().out
        hub.refused_file = ""
        assert quantize_rskill.main() == 0
        assert "model.safetensors" in hub.commits[0]
    close_session()
    assert list(tmp_path.glob("openral-rskill-quant-*")) == [pack]
