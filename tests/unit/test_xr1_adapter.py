"""Pure contract checks for the XR-1 policy adapter."""

from __future__ import annotations

import shutil
from collections import deque
from pathlib import Path

import numpy as np
import pytest
from openral_core.exceptions import ROSConfigError
from openral_rskill.quantization_gate import pro_quantization_installed
from openral_sim.policies.xr1 import (
    _history_sample,
    _preprocess_image,
    _quantization_mode,
    _rc365_state,
    _require_remote_code_ack,
    _resolve_model_id,
    _vlabench_targets,
)


def test_remote_code_requires_explicit_ack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENRAL_ALLOW_REMOTE_CODE", raising=False)
    with pytest.raises(ROSConfigError, match="OPENRAL_ALLOW_REMOTE_CODE=1"):
        _require_remote_code_ack()


def test_model_id_requires_a_full_commit_sha(tmp_path: Path) -> None:
    """XR-1 runs checkpoint Python, so a movable branch/tag revision is refused."""
    from openral_core import VLASpec
    from openral_sim._quantization import QuantPlan

    bf16 = QuantPlan("bf16", False, "manifest", {})
    src = Path(__file__).parents[2] / "rskills" / "xr1-vlabench"
    pinned = _resolve_model_id(VLASpec(id="xr1", weights_uri=str(src)), bf16)
    upstream = (
        "hf://XiaomiRobotics/Xiaomi-Robotics-1-VLABench@2dfc33b390478f71737eacb4748333e6d8638a06"
    )
    assert pinned == upstream

    skill = tmp_path / "xr1-vlabench"
    shutil.copytree(src, skill)
    manifest = skill / "rskill.yaml"
    manifest.write_text(
        manifest.read_text().replace("@2dfc33b390478f71737eacb4748333e6d8638a06", "@main")
    )
    with pytest.raises(ROSConfigError, match="40-hex commit sha"):
        _resolve_model_id(VLASpec(id="xr1", weights_uri=str(skill)), bf16)


def test_the_int4_variant_loads_its_own_pinned_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    """ADR-0139: int4 reads ``variants.int4.weights_uri`` (the NF4 pack), bf16 the upstream."""
    from openral_core import RSkillManifest, VLASpec
    from openral_sim._quantization import QUANTIZATION_DTYPE_ENV, plan_quantization

    root = Path(__file__).parents[2]
    manifest = RSkillManifest.from_yaml(str(root / "rskills" / "xr1-vlabench" / "rskill.yaml"))
    spec = VLASpec(id="xr1", weights_uri="rskills/xr1-vlabench")
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "int4")
    plan = plan_quantization(spec, manifest)
    assert _resolve_model_id(spec, plan) == (
        "hf://OpenRAL/rskill-xr1-franka_panda-vlabench@b41e564376d57b3edf4be14a5ec439b7bcfbfd28"
    )
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "bf16")
    plan = plan_quantization(spec, manifest)
    assert _resolve_model_id(spec, plan) == manifest.weights_uri
    assert _quantization_mode(plan) == "none"


def test_the_int4_variant_keeps_the_signed_skills_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """``OPENRAL_REQUIRE_SIGNED_SKILLS=1`` fails closed on the variant's pack too."""
    from openral_core import RSkillManifest, VLASpec
    from openral_sim._quantization import QUANTIZATION_DTYPE_ENV, plan_quantization

    root = Path(__file__).parents[2]
    manifest = RSkillManifest.from_yaml(str(root / "rskills" / "xr1-vlabench" / "rskill.yaml"))
    spec = VLASpec(id="xr1", weights_uri="rskills/xr1-vlabench")
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "int4")
    plan = plan_quantization(spec, manifest)
    monkeypatch.setenv("OPENRAL_REQUIRE_SIGNED_SKILLS", "1")
    with pytest.raises(ROSConfigError):
        _resolve_model_id(spec, plan)


@pytest.mark.skipif(
    not pro_quantization_installed(), reason="needs OpenRAL Pro quantization (ADR-0123)"
)
def test_int4_manifest_selects_nf4_sidecar(monkeypatch: pytest.MonkeyPatch) -> None:
    from openral_core import QuantizationConfig, RSkillManifest, VLASpec
    from openral_sim._quantization import QUANTIZATION_DTYPE_ENV, resolve_quant_plan

    root = Path(__file__).parents[2]
    manifest = RSkillManifest.from_yaml(str(root / "rskills" / "xr1-vlabench" / "rskill.yaml"))
    spec = VLASpec(id="xr1", weights_uri="rskills/xr1-vlabench")
    monkeypatch.delenv(QUANTIZATION_DTYPE_ENV, raising=False)
    # Under Pro the manifest's pro_default (int4) runs; its variant ships a pack.
    assert _quantization_mode(resolve_quant_plan(spec, manifest)) == "prequantized_nf4"
    # An int4 variant without its own pack quantizes the default weights at load.
    local = manifest.model_copy(
        update={
            "quantization": QuantizationConfig(
                dtype="bf16", variants={"int4": {}}, pro_default="int4"
            )
        }
    )
    assert _quantization_mode(resolve_quant_plan(spec, local)) == "nf4"


@pytest.mark.skipif(
    not pro_quantization_installed(), reason="needs OpenRAL Pro quantization (ADR-0123)"
)
def test_xr1_honours_the_shared_override_and_rejects_int8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """XR-1 used to read only the manifest; the per-run override now reaches it."""
    from pathlib import Path

    from openral_core import RSkillManifest, VLASpec
    from openral_sim._quantization import QUANTIZATION_DTYPE_ENV, resolve_quant_plan

    root = Path(__file__).parents[2]
    manifest = RSkillManifest.from_yaml(str(root / "rskills" / "xr1-vlabench" / "rskill.yaml"))
    spec = VLASpec(id="xr1", weights_uri="rskills/xr1-vlabench")
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "bf16")
    assert _quantization_mode(resolve_quant_plan(spec, manifest)) == "none"
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "int8")
    with pytest.raises(ROSConfigError, match="does not ship dtype 'int8'"):
        _quantization_mode(resolve_quant_plan(spec, manifest))


def test_rc365_state_reorders_and_converts_quaternions() -> None:
    source = np.array(
        [1, 2, 3, 0, 0, 0, 1, 4, 5, 6, 0, 0, 0, 1, 0.1, 0.2],
        dtype=np.float32,
    )
    np.testing.assert_allclose(
        _rc365_state(source),
        np.array([1, 2, 3, 0, 0, 0, 0.1, 0.2, 4, 5, 6, 0, 0, 0], dtype=np.float32),
    )


def test_history_sample_left_pads_then_uses_interval_two() -> None:
    history = deque(
        [np.array([1], dtype=np.float32), np.array([2], dtype=np.float32)],
        maxlen=7,
    )
    np.testing.assert_array_equal(
        _history_sample(history),
        np.array([[1], [1], [1], [2]], dtype=np.float32),
    )


def test_vlabench_deltas_become_absolute_targets() -> None:
    state = np.zeros(7, dtype=np.float32)
    deltas = np.array(
        [[1, 0, 0, 0, 0, 0, -1], [1, 0, 0, 0, 0, 0, 1]],
        dtype=np.float32,
    )
    targets = _vlabench_targets(deltas, state)
    np.testing.assert_allclose(targets[:, 0], np.array([1, 2], dtype=np.float32))
    np.testing.assert_allclose(targets[:, 6], np.array([0, 1], dtype=np.float32))


def test_image_orientation_is_manifest_controlled() -> None:
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    np.testing.assert_array_equal(
        _preprocess_image(image, flip_180=False, resize=None),
        image,
    )
    np.testing.assert_array_equal(
        _preprocess_image(image, flip_180=True, resize=None),
        image[::-1, ::-1],
    )


def test_image_resize_is_manifest_controlled() -> None:
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    resized = _preprocess_image(image, flip_180=False, resize=(3, 2))
    assert resized.shape == (2, 3, 3)
