"""ADR-0139: quantized weights are variants of one rSkill, not separate rSkills.

The resolver cases load the real in-tree InternVLA-N1 manifest, the first to
declare ``quantization.variants`` (CLAUDE.md §1.11: no mocks). Expectations follow
whether OpenRAL Pro's quantization module is installed on this host.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from openral_cli._hf_publish import refuse_device_bound_artifacts
from openral_core import (
    QuantizationConfig,
    QuantizationDtype,
    QuantizationVariant,
    VLASpec,
    expected_repo_name,
    repo_name_has_dtype_segment,
    repo_name_is_canonical,
)
from openral_core.exceptions import ROSConfigError
from openral_rskill.loader import load_rskill_manifest
from openral_rskill.quantization_gate import pro_quantization_installed
from openral_sim._quantization import QUANTIZATION_DTYPE_ENV, plan_quantization

_INTERNVLA = "rskills/rskill-internvla_n1-mobile_base-vln"


def _spec(manifest_dir: str) -> VLASpec:
    manifest = load_rskill_manifest(manifest_dir)
    return VLASpec(
        id=manifest.model_family or "x",
        weights_uri=manifest_dir,
        device="auto",
        extra=dict(manifest.policy_extras),
    )


# ── Schema ─────────────────────────────────────────────────────────────────────


def test_default_runs_open_and_pro_default_runs_under_pro() -> None:
    cfg = QuantizationConfig(
        dtype="bf16",
        variants={"int4": {"weights_uri": "hf://OpenRAL/rskill-x@" + "0" * 40}},
        pro_default="int4",
    )
    assert cfg.runtime_dtype(pro_installed=False) is QuantizationDtype.BF16
    assert cfg.runtime_dtype(pro_installed=True) is QuantizationDtype.INT4
    assert cfg.declares(QuantizationDtype.INT4)
    assert not cfg.declares(QuantizationDtype.INT8)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dtype": "int4", "variants": {"int8": {}}}, "default variant must be fp32, fp16 or bf16"),
        ({"dtype": "bf16", "variants": {"bf16": {}}}, "the default dtype"),
        ({"dtype": "bf16", "pro_default": "int4"}, "not a declared variant"),
        ({"dtype": "bf16", "variants": {"int4": {"backend": "tensorrt"}}}, "TensorRT engine"),
        ({"dtype": "bf16", "variants": {"int4": {"weights_uri": "hf://Org/pack"}}}, "pin"),
        ({"dtype": "bf16", "variants": {"int4": {"weights_uri": "hf://Org/pack@main"}}}, "sha"),
        ({"dtype": "bf16", "variants": {"int4": {"weights_uri": "hf://Org/pack@0123abc"}}}, "sha"),
        ({"dtype": "bf16", "variants": {"int4": {"weights_uri": "variants/nf4/"}}}, "pattern"),
        ({"dtype": "bf16", "variants": {"int4": {"path": "variants/nf4/"}}}, "Extra inputs"),
        (
            {"dtype": "bf16", "variants": {"int4": {}}, "extra": {"pro_dtype": "int4"}},
            "not both",
        ),
    ],
)
def test_invalid_variant_declarations_are_refused(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        QuantizationConfig(**kwargs)


def test_legacy_pro_dtype_reads_as_a_variant_with_a_warning() -> None:
    extra = {"pro_dtype": "int4", "quantize_scope": "model"}
    with pytest.warns(DeprecationWarning, match="ADR-0139"):
        cfg = QuantizationConfig(dtype="bf16", extra=extra)
    assert cfg.variants == {QuantizationDtype.INT4: QuantizationVariant()}
    assert cfg.pro_default is QuantizationDtype.INT4
    # the key moves out of a copy of extra; other knobs and the caller's dict stay
    assert cfg.extra == {"quantize_scope": "model"}
    assert extra["pro_dtype"] == "int4"
    # and the migrated config round-trips
    assert QuantizationConfig.model_validate(cfg.model_dump()) == cfg


def test_legacy_pro_dtype_with_a_sub_16_bit_default_still_loads() -> None:
    """Before ADR-0139 such a config loaded; the shim keeps it loading."""
    with pytest.warns(DeprecationWarning):
        cfg = QuantizationConfig(dtype="int8", extra={"pro_dtype": "int4"})
    assert (cfg.dtype, cfg.pro_default) == (QuantizationDtype.INT8, QuantizationDtype.INT4)
    with pytest.warns(DeprecationWarning):
        same = QuantizationConfig(dtype="int4", extra={"pro_dtype": "int4"})
    assert (same.variants, same.pro_default) == ({}, None)


# ── Resolver ───────────────────────────────────────────────────────────────────


def test_internvla_declares_its_int4_variant() -> None:
    manifest = load_rskill_manifest(_INTERNVLA)
    assert manifest.quantization.dtype is QuantizationDtype.BF16
    assert set(manifest.quantization.variants) == {QuantizationDtype.INT4}
    assert manifest.quantization.pro_default is QuantizationDtype.INT4


def test_a_declared_variant_can_be_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = load_rskill_manifest(_INTERNVLA)
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "bf16")
    assert plan_quantization(_spec(_INTERNVLA), manifest).dtype == "bf16"
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "int4")
    plan = plan_quantization(_spec(_INTERNVLA), manifest)
    assert (plan.dtype, plan.quantize, plan.variant_weights_uri) == ("nf4", True, None)


def test_an_undeclared_variant_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """InternVLA ships bf16 and int4; asking for int8 must not quietly load something else."""
    manifest = load_rskill_manifest(_INTERNVLA)
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "int8")
    with pytest.raises(ROSConfigError, match="does not ship dtype 'int8'"):
        plan_quantization(_spec(_INTERNVLA), manifest)


def test_no_request_loads_the_default_or_the_pro_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(QUANTIZATION_DTYPE_ENV, raising=False)
    manifest = load_rskill_manifest(_INTERNVLA)
    plan = plan_quantization(_spec(_INTERNVLA), manifest)
    expected = ("nf4", "manifest_pro") if pro_quantization_installed() else ("bf16", "manifest")
    assert (plan.dtype, plan.source) == expected


@pytest.mark.parametrize(
    "rskill",
    [
        "locateanything-3b-nf4",
        "molmoact2-libero-nf4",
        "molmoact2-so101-nf4",
        "qwen35-4b-nf4",
        "robometer-4b",
        "topreward-qwen3vl-4b-nf4",
        "xr1-robocasa",
        "xr1-robocasa365",
        "xr1-vlabench",
    ],
)
def test_a_pack_rskill_loads_upstream_by_default_and_its_pack_at_int4(
    rskill: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The nine pre-quantized packs: pinned upstream bf16 default, NF4 pack as the int4 variant."""
    skill = f"rskills/{rskill}"
    manifest = load_rskill_manifest(skill)
    assert manifest.quantization.dtype is QuantizationDtype.BF16
    assert manifest.quantization.pro_default is QuantizationDtype.INT4
    pack = manifest.weights_uri_for(QuantizationDtype.INT4)
    assert pack is not None and pack.startswith(f"hf://{manifest.name}@")
    assert manifest.weights_uri_for(QuantizationDtype.BF16) == manifest.weights_uri
    assert manifest.weights_uri == manifest.source_repo  # the upstream, pinned
    assert manifest.weights_uri is not None and "@" in manifest.weights_uri
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "int4")
    assert plan_quantization(_spec(skill), manifest).variant_weights_uri == pack
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "bf16")
    assert plan_quantization(_spec(skill), manifest).variant_weights_uri is None


def test_a_load_time_variant_reads_the_default_weights() -> None:
    manifest = load_rskill_manifest(_INTERNVLA)
    assert manifest.weights_uri_for(QuantizationDtype.INT4) == manifest.weights_uri


def test_a_manifest_without_variants_keeps_free_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Until the Hub migration, legacy manifests still take any per-run dtype."""
    skill = "rskills/smolvla-libero"
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "fp16")
    assert plan_quantization(_spec(skill), load_rskill_manifest(skill)).dtype == "fp16"


# ── Naming ─────────────────────────────────────────────────────────────────────


def test_ids_without_a_dtype_segment_are_canonical() -> None:
    new = "OpenRAL/rskill-smolvla-franka_panda-libero_spatial"
    legacy = f"{new}-bf16"
    assert repo_name_is_canonical(new, kind="vla", model_family="smolvla")
    assert repo_name_is_canonical(legacy, kind="vla", model_family="smolvla")
    assert not repo_name_has_dtype_segment(new)
    assert repo_name_has_dtype_segment(legacy)


def test_expected_name_drops_the_dtype_once_a_manifest_declares_variants() -> None:
    manifest = load_rskill_manifest(_INTERNVLA)
    assert expected_repo_name(manifest) == "OpenRAL/rskill-internvla_n1-mobile_base-vln"
    smolvla = load_rskill_manifest("rskills/smolvla-libero")
    assert expected_repo_name(smolvla) == smolvla.name  # migrated: no dtype segment
    legacy = smolvla.model_copy(update={"name": f"{smolvla.name}-bf16"})
    assert expected_repo_name(legacy).endswith("-bf16")


# ── Publishing ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("engine", ["model.engine", "variants/fp8/model.plan", "x.TRT"])
def test_device_compiled_artifacts_are_refused(tmp_path: Path, engine: str) -> None:
    (tmp_path / "rskill.yaml").write_text("name: x\n")
    (tmp_path / engine).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / engine).write_bytes(b"\0")
    with pytest.raises(ROSConfigError, match="device-compiled"):
        refuse_device_bound_artifacts(tmp_path)


def test_onnx_and_safetensors_are_publishable(tmp_path: Path) -> None:
    for f in ("model.onnx", "model.onnx.data", "variants/nf4/model.safetensors"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(b"\0")
    refuse_device_bound_artifacts(tmp_path)
