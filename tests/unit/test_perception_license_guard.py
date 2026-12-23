"""A commercial deployment refuses non-commercial perception and reward weights."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from openral_core import RSkillLicensePosture, RSkillManifest
from openral_core.exceptions import ROSConfigError

_RSKILLS = Path(__file__).resolve().parents[2] / "rskills"
_KINDS = ("detector", "segmenter", "vlm", "reward")
_REFUSED = "Commercial deployment is blocked"


def _build(manifest: RSkillManifest) -> object:
    from openral_runner.backends.gstreamer.detector_factory import build_manifest_detector
    from openral_runner.backends.gstreamer.qwen_scene_vlm import build_scene_vlm
    from openral_runner.backends.gstreamer.segmenter_factory import build_manifest_segmenter
    from openral_runner.backends.reward.robometer_reward import build_reward_monitor

    builders: dict[str, Callable[[RSkillManifest], object]] = {
        "detector": build_manifest_detector,
        "segmenter": build_manifest_segmenter,
        "vlm": build_scene_vlm,
        "reward": build_reward_monitor,
    }
    return builders[manifest.kind](manifest)


# Vendor-reviewed licences (SAM 3) warn instead of being refused; the ack never applies.
_REVIEWED = {RSkillLicensePosture.PROPRIETARY, RSkillLicensePosture.UNKNOWN}


def _manifests(*, noncommercial: bool) -> list[Any]:
    found = []
    for path in sorted(_RSKILLS.glob("*/rskill.yaml")):
        manifest = RSkillManifest.from_yaml(str(path))
        refusable = not manifest.is_commercial_use_allowed and manifest.license not in _REVIEWED
        if manifest.kind in _KINDS and refusable is noncommercial:
            found.append(pytest.param(manifest, id=path.parent.name))
    return found


def _license_refusal(manifest: RSkillManifest) -> bool:
    """Whether the build is refused for its licence (a later, unrelated refusal is not)."""
    try:
        _build(manifest)
    except ROSConfigError as exc:
        return _REFUSED in str(exc)
    return False


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENRAL_COMMERCIAL_DEPLOYMENT", raising=False)
    monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes"])
@pytest.mark.parametrize("manifest", _manifests(noncommercial=True))
def test_commercial_deployment_refuses_noncommercial_weights(
    manifest: RSkillManifest, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", value)
    assert _license_refusal(manifest)


@pytest.mark.parametrize("manifest", _manifests(noncommercial=True))
def test_research_use_and_the_ack_are_unchanged(
    manifest: RSkillManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not _license_refusal(manifest)
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    monkeypatch.setenv("OPENRAL_ALLOW_NONCOMMERCIAL", "1")
    assert not _license_refusal(manifest)


@pytest.mark.parametrize("manifest", _manifests(noncommercial=False))
def test_other_weights_are_not_refused(
    manifest: RSkillManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    assert not _license_refusal(manifest)
