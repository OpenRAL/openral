"""Weights and processors load at the pinned revision; an unpinned load says so."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import structlog
from huggingface_hub import constants
from openral_core import RSkillManifest
from openral_core.exceptions import ROSConfigError

_REPO = Path(__file__).resolve().parents[2]
_PROPAGATOR = (
    _REPO / "packages/world_state/openral_world_state_ros/instance_mask_propagator_node.py"
)
_SAM2_SKILL = _REPO / "rskills/rskill-sam2_1-any-grasped_object_mask/rskill.yaml"


def _cached_repo(cache: Path, repo: str, revisions: dict[str, str], main: str) -> None:
    """A real huggingface_hub cache layout holding ``repo`` at several commits."""
    root = cache / f"models--{repo.replace('/', '--')}"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text(main)
    for sha, text in revisions.items():
        (root / "snapshots" / sha).mkdir(parents=True)
        (root / "snapshots" / sha / "policy_preprocessor.json").write_text(text)


def test_processor_fallback_uses_the_weights_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The processors (normalisation stats) must come from the commit the weights do."""
    from openral_sim.policies._processors import resolve_processor_dir

    pin, tip = "a" * 40, "b" * 40
    _cached_repo(tmp_path, "someone/policy", {pin: "pinned", tip: "newer"}, main=tip)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    spec: Any = SimpleNamespace(weights_uri="hf://someone/policy")
    found = Path(resolve_processor_dir(spec, "someone/policy", revision=pin))
    assert (found / "policy_preprocessor.json").read_text() == "pinned"


def test_unpinned_reference_is_logged_before_it_follows_main() -> None:
    from openral_rskill import split_repo_revision_or_main

    with structlog.testing.capture_logs() as logs:
        assert split_repo_revision_or_main("org/repo", what="OmDet") == ("org/repo", "main")
    assert [(e["event"], e["log_level"], e["repo"]) for e in logs] == [
        ("rskill.unpinned_weights", "warning", "org/repo")
    ]


def test_pinned_reference_and_local_dir_are_quiet(tmp_path: Path) -> None:
    from openral_rskill import split_repo_revision_or_main

    with structlog.testing.capture_logs() as logs:
        assert split_repo_revision_or_main("org/repo@abc", what="x") == ("org/repo", "abc")
        assert split_repo_revision_or_main(str(tmp_path), what="x") == (str(tmp_path), "main")
    assert logs == []


def test_mask_propagator_loads_the_segmenter_skills_pinned_sam2() -> None:
    tree = ast.parse(_PROPAGATOR.read_text(encoding="utf-8"))
    constants_ = {
        node.targets[0].id: str(node.value.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    uri = RSkillManifest.from_yaml(str(_SAM2_SKILL)).weights_uri
    assert uri == f"hf://{constants_['WEIGHTS']}@{constants_.get('WEIGHTS_REVISION')}"
    loads = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_pretrained"
    ]
    assert loads
    for call in loads:
        revision = next((k.value for k in call.keywords if k.arg == "revision"), None)
        assert isinstance(revision, ast.Name), f"line {call.lineno} loads the moving main"
        assert revision.id == "WEIGHTS_REVISION"


def test_robotwin_assets_use_the_commit_the_hal_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    """The simulator's assets and the HAL's robot model come from one constant."""
    from openral_hal import _robotwin_aloha_agilex_assets as hal
    from openral_sim.backends import robotwin

    pinned = hal.ROBOTWIN_ASSETS_REVISION
    assert pinned not in Path(robotwin.__file__).read_text()
    bumped = "b" * 40
    monkeypatch.setattr(hal, "ROBOTWIN_ASSETS_REVISION", bumped)
    monkeypatch.setattr(robotwin, "_ROBOTWIN_SIDECAR_HOME", Path("/nonexistent"))
    monkeypatch.delenv(robotwin._SIDECAR_PYTHON_ENV, raising=False)
    monkeypatch.delenv(robotwin._AUTO_PROVISION_ENV, raising=False)
    with pytest.raises(ROSConfigError, match=bumped):  # the manual recipe
        robotwin._sidecar_python()
