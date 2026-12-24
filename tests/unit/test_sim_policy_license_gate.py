"""`openral sim run` and `openral benchmark` apply the runner's license rule.

Both build their policy in ``openral_sim.make_policy``. The refusals below stop
before any policy dependency is imported or weight is fetched, so these are real
calls with real in-tree manifests.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from openral_core import PhysicsBackend, SceneSpec, SimEnvironment, TaskSpec, VLASpec
from openral_core.exceptions import ROSConfigError
from openral_sim import make_policy
from openral_sim.factory import _check_policy_license

_RSKILLS = Path(__file__).resolve().parents[2] / "rskills"


def _env(vla_id: str, weights_uri: str) -> SimEnvironment:
    return SimEnvironment(
        robot_id="franka_panda",
        scene=SceneSpec(id="mock", backend=PhysicsBackend.MOCK, backend_options={"action_dim": 7}),
        task=TaskSpec(id="mock/0", scene_id="mock", instruction="pick the cube", max_steps=1),
        vla=VLASpec(id=vla_id, weights_uri=weights_uri),
    )


@pytest.fixture(autouse=True)
def _no_license_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENRAL_COMMERCIAL_DEPLOYMENT", raising=False)
    monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)


@pytest.mark.parametrize(
    ("vla_id", "weights_uri"),
    [
        ("pi05", str(_RSKILLS / "pi05-droid-jointpos-arena")),
        ("smolvla", str(_RSKILLS / "smolvla-maniskill-franka")),
        ("smolvla", "hf://lerobot/smolvla_base"),
    ],
    ids=["non-commercial", "unknown", "no-manifest"],
)
def test_commercial_simulation_refuses_uncleared_weights(
    vla_id: str, weights_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _env(vla_id, weights_uri)
    _check_policy_license(env)  # not a commercial deployment: nothing changes
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    with pytest.raises(ROSConfigError, match="OPENRAL_ALLOW_NONCOMMERCIAL=1"):
        make_policy(env)
    monkeypatch.setenv("OPENRAL_ALLOW_NONCOMMERCIAL", "1")
    _check_policy_license(env)


def test_commercial_simulation_runs_permissive_and_weightless_policies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    _check_policy_license(_env("act", str(_RSKILLS / "act-aloha")))
    _check_policy_license(_env("pi05", str(_RSKILLS / "pi05-libero-int8")))
    make_policy(_env("zero", "mock://noop"))
