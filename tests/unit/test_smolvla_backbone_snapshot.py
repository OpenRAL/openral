"""``_config_with_local_backbone``: SmolVLA's backbone files come from one local snapshot.

Real checkpoint (the SO-101 eraser-place rSkill, pinned SHA) and the real
SmolVLM2 backbone repo; skipped when lerobot or the HF cache/network is
unavailable (CLAUDE.md §1.11).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from structlog.testing import capture_logs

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
    configuration.SmolVLAConfig(load_vlm_weights=True)._save_pretrained(tmp_path)
    with capture_logs() as events:
        _, backbone_id = _config_with_local_backbone(str(tmp_path), None)
    assert [e["event"] for e in events] == ["rskill.unpinned_weights"]
    assert backbone_id in str(events)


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
