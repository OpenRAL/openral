"""``_config_with_local_backbone``: SmolVLA's backbone files come from one local snapshot.

Real checkpoint (the SO-101 eraser-place rSkill, pinned SHA) and the real
SmolVLM2 backbone repo; skipped when lerobot or the HF cache/network is
unavailable (CLAUDE.md §1.11).
"""

from __future__ import annotations

import ast
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from structlog.testing import capture_logs

from tests.unit.fakes.fake_hub import FakeHub, fake_hub, use_hub

_REPO = "OpenRAL/rskill-smolvla-so101-eraser_place"
_REV = "7a9a8a0684b28fb6470f25d333aa65e31c8b781b"


def test_backbone_resolves_to_a_local_snapshot_and_keeps_the_hub_id() -> None:
    pytest.importorskip("lerobot.policies.smolvla.configuration_smolvla")
    from openral_sim.policies.smolvla import _config_with_local_backbone

    try:
        config, backbone_id = _config_with_local_backbone(_REPO, _REV)
    except OSError as exc:  # no HF cache and no network
        pytest.skip(f"checkpoint unavailable: {exc}")

    assert backbone_id == "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    local = Path(config.vlm_model_name)
    assert local.is_dir()
    for name in ("config.json", "processor_config.json", "tokenizer.json"):
        assert (local / name).is_file(), name


def test_an_unpinned_backbone_is_reported(tmp_path: Path) -> None:
    """The rSkill's own pin does not cover the backbone's config and tokenizer."""
    configuration = pytest.importorskip("lerobot.policies.smolvla.configuration_smolvla")
    from openral_sim.policies.smolvla import _config_with_local_backbone

    # load_vlm_weights leaves the backbone to transformers, so nothing is downloaded here.
    config = configuration.SmolVLAConfig(vlm_model_name="someone/a-vlm", load_vlm_weights=True)
    config._save_pretrained(tmp_path)
    with capture_logs() as events:
        config, backbone_id = _config_with_local_backbone(str(tmp_path), None)
    assert [e["event"] for e in events] == ["rskill.unpinned_weights"]
    assert "someone/a-vlm" in str(events)
    assert config.vlm_model_name == backbone_id == "someone/a-vlm"


_BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
_MAIN = "b" * 40


def _tokenizer(word_id: int) -> bytes:
    """A real tokenizer that gives every word the id ``word_id``."""
    models = pytest.importorskip("tokenizers.models")
    tokenizers = pytest.importorskip("tokenizers")
    model = models.WordLevel({"[PAD]": 0, "[UNK]": word_id}, unk_token="[UNK]")
    return str(tokenizers.Tokenizer(model).to_str()).encode()


@pytest.fixture
def backbone_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHub]:
    """The backbone repo, whose ``main`` has moved on from the pinned commit."""
    pytest.importorskip("lerobot.policies.smolvla.configuration_smolvla")
    from openral_sim.policies.smolvla import _BACKBONE_COMMITS

    steps = [
        {
            "registry_name": "tokenizer_processor",
            "config": {"max_length": 2, "tokenizer_name": _BACKBONE},
        }
    ]
    settings = {"tokenizer_class": "PreTrainedTokenizerFast", "pad_token": "[PAD]"}
    files = {
        "config.json": b"{}",
        "tokenizer_config.json": json.dumps(settings).encode(),
        "model.safetensors": b"weights",
        "onnx/model.onnx": b"graph",
        "policy_preprocessor.json": json.dumps({"name": "pre", "steps": steps}).encode(),
        "policy_postprocessor.json": json.dumps({"name": "post", "steps": []}).encode(),
    }
    with fake_hub(_BACKBONE, _MAIN, {**files, "tokenizer.json": _tokenizer(2)}) as hub:
        hub.commits[_BACKBONE_COMMITS[_BACKBONE]] = {**files, "tokenizer.json": _tokenizer(1)}
        use_hub(hub.url, tmp_path / "hub", monkeypatch)
        yield hub


@pytest.mark.parametrize("own_weights", [False, True], ids=["checkpoint", "backbone"])
def test_a_known_backbone_is_loaded_at_its_pinned_commit(
    backbone_hub: FakeHub, tmp_path: Path, own_weights: bool
) -> None:
    """The config, the tokenizer and, where they are loaded, the weights followed ``main``."""
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from openral_sim.policies.smolvla import _BACKBONE_COMMITS, _config_with_local_backbone

    SmolVLAConfig(load_vlm_weights=own_weights)._save_pretrained(tmp_path)
    with capture_logs() as events:
        config, backbone_id = _config_with_local_backbone(str(tmp_path), None)
    folder = Path(config.vlm_model_name)
    assert (folder.name, backbone_id) == (_BACKBONE_COMMITS[_BACKBONE], _BACKBONE)
    assert (folder / "tokenizer.json").read_bytes() == _tokenizer(1)
    assert (folder / "model.safetensors").exists() is own_weights
    assert not (folder / "onnx").exists()
    assert "rskill.unpinned_weights" not in [e["event"] for e in events]
    assert _MAIN not in {commit for commit, _ in backbone_hub.opened}


@pytest.mark.parametrize("saved", [True, False], ids=["saved processors", "from statistics"])
def test_the_task_is_tokenized_with_the_pinned_backbone(
    backbone_hub: FakeHub, tmp_path: Path, saved: bool
) -> None:
    """The saved pipeline names the tokenizer by its repo, so it came from ``main``."""
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from openral_core.schemas import RSkillManifest
    from openral_sim.policies import smolvla

    SmolVLAConfig(device="cpu", tokenizer_max_length=2)._save_pretrained(tmp_path)
    config, backbone_id = smolvla._config_with_local_backbone(str(tmp_path), None)
    folder, config.vlm_model_name = config.vlm_model_name, backbone_id
    manifest = RSkillManifest.from_yaml("rskills/smolvla-libero/rskill.yaml")
    assert manifest.processors is not None
    names = ("policy_preprocessor.json", "policy_postprocessor.json") if saved else ("no", "none")
    uris = [f"hf://{_BACKBONE}@{_MAIN}/{name}" for name in names]
    changed = manifest.processors.model_copy(
        update={"preprocessor_uri": uris[0], "postprocessor_uri": uris[1]}
    )
    dataset = {"processors": changed, "dataset_uri": f"hf://a/b@{_MAIN}"}
    manifest = manifest.model_copy(update=dataset)
    # The dataset's statistics are in the client's cache: this Hub has one repo, the backbone.
    statistics = tmp_path / "hub" / "datasets--a--b" / "snapshots" / _MAIN / "meta" / "stats.json"
    statistics.parent.mkdir(parents=True)
    statistics.write_text(json.dumps({"observation.state": {"mean": [0.5], "std": [2.0]}}))
    pre, _ = smolvla._resolve_smolvla_processors(
        manifest, "a/b", SimpleNamespace(config=config), make_pre_post_processors, folder
    )
    (step,) = [s for s in pre.steps if hasattr(s, "input_tokenizer")]
    assert step.input_tokenizer("a")["input_ids"] == [1]
    assert config.vlm_model_name == _BACKBONE
    if not saved:
        (normalizer,) = [s for s in pre.steps if hasattr(s, "stats")]
        assert normalizer.stats["observation.state"]["mean"] == [0.5]


@pytest.mark.parametrize("adapter", ["smolvla", "act", "pi05"])
def test_the_pro_hook_gets_the_pinned_revision(adapter: str) -> None:
    source = Path(__file__).resolve().parents[2] / "python/sim/src/openral_sim/policies"
    tree = ast.parse((source / f"{adapter}.py").read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "maybe_attach_pro_hooks"
    ]
    assert calls
    assert all("revision" in {k.arg for k in call.keywords} for call in calls)
