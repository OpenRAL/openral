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
    refused = bool(commercial) and not allow and not posture.allows_commercial_use
    assert runner_loads is not refused


@pytest.mark.parametrize("allow", ["", "1"])
@pytest.mark.parametrize("name", ["sam3-locator", "sam3-continuous"])
def test_palette_offers_only_detectors_whose_node_loads(
    monkeypatch: pytest.MonkeyPatch, name: str, allow: str
) -> None:
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    monkeypatch.setenv("OPENRAL_ALLOW_NONCOMMERCIAL", allow)
    skill = RSkillManifest.from_yaml(str(_MANIFEST.parents[1] / name / "rskill.yaml"))
    palette = build_tool_palette(
        installed_skills=[skill], robot_capabilities=RobotCapabilities(embodiment_tags=[])
    )
    offered = [d.rskill_id for d in palette.on_demand_detectors]
    offered += [d.rskill_id for d in palette.continuous_detectors]
    assert offered == ([skill.name] if allow else [])


@pytest.mark.parametrize("value", ["2", "enabled", "yess", "commercial"])
def test_an_unknown_commercial_value_is_refused(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Read as "not commercial", a typo would load weights the operator meant to refuse."""
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", value)
    with pytest.raises(ROSConfigError, match=f"OPENRAL_COMMERCIAL_DEPLOYMENT='{value}'"):
        commercial_deployment_from_env()


@pytest.mark.parametrize("value", ["", " ", "0", "false", "No", "OFF"])
def test_a_no_is_not_commercial(value: str) -> None:
    assert not commercial_deployment_from_env({"OPENRAL_COMMERCIAL_DEPLOYMENT": value})
