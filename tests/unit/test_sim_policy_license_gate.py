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
from openral_sim.factory import check_policy_license
from openral_sim.policies._policy_loading import load_manifest_for_spec, require_known_license
from openral_sim.registry import POLICIES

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
    check_policy_license(env)  # not a commercial deployment: nothing changes
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    with pytest.raises(ROSConfigError, match="OPENRAL_ALLOW_NONCOMMERCIAL=1"):
        make_policy(env)
    monkeypatch.setenv("OPENRAL_ALLOW_NONCOMMERCIAL", "1")
    check_policy_license(env)


def test_commercial_simulation_runs_permissive_and_weightless_policies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    check_policy_license(_env("act", str(_RSKILLS / "act-aloha")))
    check_policy_license(_env("pi05", str(_RSKILLS / "pi05-libero-int8")))
    make_policy(_env("zero", "mock://noop"))


#: A family, a skill whose license allows commercial use, and the setting that names another
#: checkpoint: an environment variable, or ``model_id`` in ``vla.extra``.
_OVERRIDES = [
    ("lingbot_vla", "lingbot-vla-4b-robotwin", "OPENRAL_LINGBOT_VLA_CKPT"),
    ("lingbot_vla", "lingbot-vla-4b-robotwin", "model_id"),
    ("lingbot_vla2", "lingbot-vla-4b-robotwin", "OPENRAL_LINGBOT_VLA2_CKPT"),
    ("rldx", "act-aloha", "OPENRAL_RLDX_MODEL_ID"),  # RLDX-1 itself is non-commercial
    ("rldx", "act-aloha", "model_id"),
    ("diffuser_actor", "3d-diffuser-actor-rlbench", "OPENRAL_3DDA_CHECKPOINT"),
    ("gr00t_b1k", "gr00t-n17-b1k-turning-on-radio", "OPENRAL_BEHAVIOR_GROOT_CHECKPOINT"),
]


@pytest.mark.parametrize(("vla_id", "skill", "setting"), _OVERRIDES)
def test_a_commercial_deployment_refuses_a_checkpoint_the_manifest_does_not_name(
    vla_id: str, skill: str, setting: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The license that was checked is the manifest's, not that of the other checkpoint."""
    env = _env(vla_id, str(_RSKILLS / skill))
    env.scene.backend_options["rlbench_task"] = "close_jar"
    if setting == "model_id":
        env.vla.extra["model_id"] = str(tmp_path)
    else:
        monkeypatch.setenv(setting, str(tmp_path))
    for name in ("RLDX", "RLBENCH", "LINGBOT_VLA", "LINGBOT_VLA2", "BEHAVIOR_GROOT"):
        monkeypatch.setenv(f"OPENRAL_{name}_AUTO_SPAWN", "0")
    monkeypatch.setenv("OPENRAL_3DDA_REPO", str(tmp_path))
    monkeypatch.setenv(
        "OPENRAL_QUANTIZATION_DTYPE", "fp32" if vla_id == "diffuser_actor" else "bf16"
    )
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    check_policy_license(env)  # the skill's own license is fine
    refusal = f"{str(tmp_path)!r} is not a checkpoint the rSkill's manifest names"
    with pytest.raises(ROSConfigError) as caught:
        POLICIES.get(vla_id)(env)
    assert refusal in str(caught.value)
    monkeypatch.setenv("OPENRAL_ALLOW_NONCOMMERCIAL", "1")
    try:
        POLICIES.get(vla_id)(env)
    except Exception as exc:  # each adapter's own next error: there is no checkpoint
        assert "OPENRAL_COMMERCIAL_DEPLOYMENT" not in str(exc)
        assert refusal not in str(exc)


def test_naming_the_manifests_own_checkpoint_is_no_other_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    manifest = load_manifest_for_spec(_env("act", str(_RSKILLS / "act-aloha")).vla)
    assert manifest is not None and manifest.weights_uri is not None
    require_known_license(manifest.weights_uri.removeprefix("hf://"), manifest, what="test")
    with pytest.raises(ROSConfigError, match="its license is unknown"):
        require_known_license(manifest.weights_uri.partition("@")[0], manifest, what="test")


def test_the_manifests_own_file_is_recognised_however_it_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``checkpoints/x`` was refused where the manifest says ``local://checkpoints/x``."""
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    monkeypatch.chdir(tmp_path)
    for name in ("checkpoints/mine", "checkpoints/other"):
        (tmp_path / name).mkdir(parents=True)
    manifest = load_manifest_for_spec(_env("act", str(_RSKILLS / "act-aloha")).vla)
    assert manifest is not None
    onnx = {"act_device_onnx_uri": "local://checkpoints/act.onnx"}
    changes = {"weights_uri": "local://checkpoints/mine", "policy_extras": onnx}
    manifest = manifest.model_copy(update=changes)
    mine = "checkpoints/mine"
    for written in (mine, f"./{mine}", f"local://{mine}", str(tmp_path / mine), f"{mine}/"):
        require_known_license(written, manifest, what="test")
    for written in ("checkpoints/other", "local://checkpoints/other", f"hf://{mine}"):
        with pytest.raises(ROSConfigError, match="its license is unknown"):
            require_known_license(written, manifest, what="test")
    (tmp_path / "checkpoints/act.onnx").write_bytes(b"")
    require_known_license("checkpoints/act.onnx", manifest, what="ACT", extra="act_device_onnx_uri")
    with pytest.raises(ROSConfigError, match="its license is unknown"):
        require_known_license("checkpoints/act.onnx", manifest, what="ACT")
