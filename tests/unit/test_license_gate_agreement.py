"""The planner is offered exactly the skills whose licence the runner will load."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from openral_core import RobotCapabilities, RSkillLicensePosture, RSkillManifest
from openral_core.exceptions import ROSConfigError
from openral_core.licensing import commercial_deployment_from_env
from openral_reasoner.palette import build_tool_palette
from openral_rskill.loader import rSkill

_MANIFEST = Path(__file__).resolve().parents[2] / "rskills" / "act-aloha" / "rskill.yaml"


@pytest.mark.parametrize("posture", list(RSkillLicensePosture))
@pytest.mark.parametrize("commercial", ["", "1", "TRUE"])
@pytest.mark.parametrize("allow", ["", "1"])
def test_palette_offers_what_the_runner_loads(
    monkeypatch: pytest.MonkeyPatch, posture: RSkillLicensePosture, commercial: str, allow: str
) -> None:
    monkeypatch.setitem(os.environ, "OPENRAL_COMMERCIAL_DEPLOYMENT", commercial)
    monkeypatch.setitem(os.environ, "OPENRAL_ALLOW_NONCOMMERCIAL", allow)
    skill = RSkillManifest.from_yaml(str(_MANIFEST)).model_copy(update={"license": posture})
    palette = build_tool_palette(  # as the reasoner calls it: no commercial_deployment
        installed_skills=[skill],
        robot_capabilities=RobotCapabilities(
            embodiment_tags=skill.embodiment_tags,
            **{flag: True for flag in skill.capabilities_required},
        ),
    )
    try:
        rSkill._check_license(skill, commercial_use=commercial_deployment_from_env())
        runner_loads = True
    except ROSConfigError:
        runner_loads = False
    assert (skill.name in palette.execute_rskill_ids) is runner_loads
    if commercial and not allow and posture is RSkillLicensePosture.NVIDIA_NON_COMMERCIAL:
        assert not runner_loads
