"""ACT and Diffusion adapters never return actions in the policy's normalised space.

A lerobot policy trained on normalised data emits normalised actions. The statistics that
undo it live in the processor files the rSkill manifest declares, or (older checkpoints) in
``model.safetensors``. With neither, the adapter must refuse: its output becomes joint targets.

Real tiny lerobot policies are saved into an on-disk Hugging Face cache, which the real hub
client then reads offline. Nothing is downloaded and nothing is mocked.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from openral_core import VLASpec
from openral_core.exceptions import ROSConfigError

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot.policies.act.modeling_act")
pytest.importorskip("diffusers", reason="lerobot's Diffusion Policy needs diffusers")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SHA = "0" * 40
_DIM = 14  # the ALOHA manifest's state_contract.dim
_SKILL = {"act": "act-aloha", "diffusion": "diffusion-pusht"}
_IMAGE = {"act": "observation.images.top", "diffusion": "observation.image"}
_KINDS = {"act": ("mean", "std"), "diffusion": ("min", "max")}


@dataclass
class _Checkpoint:
    """One saved policy: its rSkill directory and its lerobot postprocessor."""

    skill_dir: Path
    postprocessor: Any


def _checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    *,
    processors: bool = False,
    stats_in_weights: bool = False,
    identity: bool = False,
) -> _Checkpoint:
    from huggingface_hub import constants
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.factory import make_pre_post_processors
    from safetensors.torch import load_file, save_file

    features: dict[str, Any] = {
        "input_features": {
            "observation.state": PolicyFeature(FeatureType.STATE, (_DIM,)),
            _IMAGE[family]: PolicyFeature(FeatureType.VISUAL, (3, 96, 96)),
        },
        "output_features": {"action": PolicyFeature(FeatureType.ACTION, (_DIM,))},
        "device": "cpu",
        "pretrained_backbone_weights": None,
    }
    if identity:
        features["normalization_mapping"] = dict.fromkeys(
            ("VISUAL", "STATE", "ACTION"), NormalizationMode.IDENTITY
        )
    if family == "act":
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy

        policy: Any = ACTPolicy(
            ACTConfig(
                **features,
                chunk_size=4,
                n_action_steps=1,
                dim_model=32,
                n_heads=2,
                dim_feedforward=32,
                n_encoder_layers=1,
                n_vae_encoder_layers=1,
            )
        )
    else:
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

        policy = DiffusionPolicy(
            DiffusionConfig(
                **features, down_dims=(16, 32), num_inference_steps=2, crop_shape=(84, 84)
            )
        )

    repo = tmp_path / "hub" / "models--lerobot--norm-stats-test"
    snapshot = repo / "snapshots" / _SHA
    snapshot.mkdir(parents=True)
    policy.save_pretrained(snapshot)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)

    stats = {
        key: {
            "min": torch.full(shape, -3.0),
            "max": torch.full(shape, 5.0),
            "mean": torch.full(shape, 2.0),
            "std": torch.full(shape, 4.0),
        }
        for key, shape in (
            ("observation.state", (_DIM,)),
            ("action", (_DIM,)),
            (_IMAGE[family], (3, 1, 1)),
        )
    }
    pre, post = make_pre_post_processors(policy.config, dataset_stats=stats)
    if processors:
        pre.save_pretrained(snapshot)
        post.save_pretrained(snapshot)
    if stats_in_weights:
        weights = load_file(snapshot / "model.safetensors")
        for kind in _KINDS[family]:
            weights[f"normalize_inputs.buffer_observation_state.{kind}"] = stats[
                "observation.state"
            ][kind]
            weights[f"unnormalize_outputs.buffer_action.{kind}"] = stats["action"][kind]
        save_file(weights, snapshot / "model.safetensors")

    manifest = yaml.safe_load((_REPO_ROOT / "rskills" / _SKILL[family] / "rskill.yaml").read_text())
    uri = f"hf://lerobot/norm-stats-test@{_SHA}"
    manifest["weights_uri"] = uri
    if processors:
        manifest["processors"] = {
            "preprocessor_uri": f"{uri}/policy_preprocessor.json",
            "postprocessor_uri": f"{uri}/policy_postprocessor.json",
        }
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    (skill_dir / "rskill.yaml").write_text(yaml.safe_dump(manifest))
    return _Checkpoint(skill_dir, post)


def _build(family: str, checkpoint: _Checkpoint) -> Any:
    from openral_sim.policies.act import _build_act
    from openral_sim.policies.diffusion import _build_diffusion

    return {"act": _build_act, "diffusion": _build_diffusion}[family](
        SimpleNamespace(
            vla=VLASpec(id=family, weights_uri=str(checkpoint.skill_dir), device="cpu"),
            scene=SimpleNamespace(cameras=None),
        )
    )


def _raw_and_returned(family: str, adapter: Any) -> tuple[Any, np.ndarray[Any, Any]]:
    """Step once; return the policy's own output and what the adapter handed on."""
    raw: list[Any] = []
    select = adapter._policy.select_action

    def _record(*args: Any, **kwargs: Any) -> Any:
        out = select(*args, **kwargs)
        raw.append(out.clone())
        return out

    adapter._policy.select_action = _record
    camera = adapter._image_key if family == "diffusion" else adapter._camera_keys[0]
    returned = adapter.step(
        {
            "images": {camera: np.zeros((96, 96, 3), np.uint8)},
            "state": np.zeros(_DIM, np.float32),
        },
        "",
    )
    return raw[0], np.asarray(returned)


@pytest.mark.parametrize("family", ["act", "diffusion"])
@pytest.mark.parametrize("source", ["processors", "stats_in_weights"])
def test_actions_are_unnormalised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, source: str
) -> None:
    checkpoint = _checkpoint(tmp_path, monkeypatch, family, **{source: True})
    raw, returned = _raw_and_returned(family, _build(family, checkpoint))
    np.testing.assert_allclose(returned, checkpoint.postprocessor(raw)[0].numpy(), atol=1e-5)
    assert not np.allclose(returned, raw[0].numpy())


@pytest.mark.parametrize("family", ["act", "diffusion"])
def test_missing_statistics_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    checkpoint = _checkpoint(tmp_path, monkeypatch, family)
    with pytest.raises(ROSConfigError, match="ACTION and STATE"):
        _build(family, checkpoint)


@pytest.mark.parametrize("family", ["act", "diffusion"])
def test_identity_normalisation_needs_no_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    checkpoint = _checkpoint(tmp_path, monkeypatch, family, identity=True)
    raw, returned = _raw_and_returned(family, _build(family, checkpoint))
    np.testing.assert_allclose(returned, raw[0].numpy(), atol=1e-6)
