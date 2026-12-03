"""Unified quantization resolution — one env var, one manifest home.

Every case loads a REAL in-tree rSkill manifest (CLAUDE.md §1.11): no mocks,
no synthetic manifests. The regression table is the point of the file — the
unification must not change which dtype any shipped skill loads at.
"""

from __future__ import annotations

import pytest
from openral_core import QuantizationConfig, QuantizationDtype, VLASpec, assert_vla_reward_fits
from openral_core.exceptions import ROSConfigError, ROSGPUMemoryError
from openral_rskill.loader import load_rskill_manifest
from openral_rskill.quantization_gate import pro_quantization_installed
from openral_sim._quantization import (
    QUANTIZATION_DTYPE_ENV,
    canonical_quant_token,
    plan_quantization,
    quantization_extra,
    require_supported_dtype,
    resolved_runtime_dtype,
    sidecar_quant_token,
)


def _spec(skill: str) -> VLASpec:
    """Build the VLASpec exactly as ``_load_or_build_env`` does."""
    manifest = load_rskill_manifest(f"rskills/{skill}")
    return VLASpec(
        id=manifest.model_family or "x",
        weights_uri=f"rskills/{skill}",
        device="auto",
        extra=dict(manifest.policy_extras),
    )


# (skill, adapter default, dtype that loads on open, dtype that loads under Pro)
#
# A regression here means a shipped checkpoint silently changed precision. Since
# ADR-0139 the quantized rSkills load a full-precision default on open and their
# declared variant (``pro_default``) under Pro; the Pro column is the dtype each
# loaded at before the migration.
_SHIPPED: list[tuple[str, str | None, str, str]] = [
    ("pi05-libero-int8", None, "bf16", "int8"),
    # Pre-quantized packs: the upstream bf16 open, their NF4 pack variant under Pro.
    ("molmoact2-libero-nf4", None, "bf16", "nf4"),
    ("openvla-oft-simpler-widowx-nf4", None, "bf16", "nf4"),
    # GR00T's only unpacked load path is fp32 (the checkpoint is stored bf16).
    ("gr00t-n17-libero", "nf4", "fp32", "nf4"),
    ("gr00t-n17-b1k-turning-on-radio", "nf4", "bf16", "nf4"),
    ("rldx1-ft-libero-nf4", "nf4", "bf16", "nf4"),
    ("rldx1-ft-gr1-nf4", "nf4", "bf16", "nf4"),
    ("xr1-vlabench", None, "bf16", "nf4"),
    ("smolvla-libero", None, "bf16", "bf16"),
    ("act-aloha", None, "fp32", "fp32"),
    ("diffusion-pusht", None, "fp32", "fp32"),
    # xvla-libero stores F32 and its config.dtype is float32; the manifest used
    # to claim bf16 while fp32 ran.
    ("xvla-libero", None, "fp32", "fp32"),
]


@pytest.mark.parametrize(("skill", "default", "on_open", "under_pro"), _SHIPPED)
def test_shipped_skill_dtype_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, skill: str, default: str | None, on_open: str, under_pro: str
) -> None:
    """Each in-tree skill resolves to its declared default, or its variant under Pro."""
    monkeypatch.delenv(QUANTIZATION_DTYPE_ENV, raising=False)
    expected = under_pro if pro_quantization_installed() else on_open
    manifest = load_rskill_manifest(f"rskills/{skill}")
    plan = plan_quantization(_spec(skill), manifest, default=default)
    assert plan.dtype == expected
    assert plan.quantize is (expected in {"nf4", "int8"})


def test_internvla_runs_bf16_on_open_and_nf4_under_pro(monkeypatch: pytest.MonkeyPatch) -> None:
    """``quantization.pro_default``: one manifest, bf16 on open, NF4 once Pro is installed.

    Runs either way: the expectation follows whether Pro is installed on this host.
    """
    monkeypatch.delenv(QUANTIZATION_DTYPE_ENV, raising=False)
    skill = "rskill-internvla_n1-mobile_base-vln"
    manifest = load_rskill_manifest(f"rskills/{skill}")
    pro = pro_quantization_installed()
    plan = plan_quantization(_spec(skill), manifest, default="bf16")
    assert (plan.dtype, plan.source) == (("nf4", "manifest_pro") if pro else ("bf16", "manifest"))
    # The VRAM checks budget the same dtype the load picks.
    assert manifest.active_min_vram_gb(pro_installed=False) == 16.6
    assert manifest.active_min_vram_gb(pro_installed=True) == 7.0
    # An explicit override still wins over pro_default.
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "bf16")
    assert plan_quantization(_spec(skill), manifest, default="bf16").dtype == "bf16"


def test_vram_checks_budget_the_resolved_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pair check budgets what loads: an env override beats ``pro_default``.

    A Pro host running InternVLA-N1 with ``OPENRAL_QUANTIZATION_DTYPE=bf16`` loads
    16.6 GB; budgeting the manifest's Pro dtype (7.0 GB) accepted a pair that OOMs.
    """
    vla = load_rskill_manifest("rskills/rskill-internvla_n1-mobile_base-vln")
    reward = load_rskill_manifest("rskills/robometer-4b")  # int4, 5.5 GB

    monkeypatch.delenv(QUANTIZATION_DTYPE_ENV, raising=False)
    pro = pro_quantization_installed()
    # No override: the resolver agrees with the manifest-only path.
    assert resolved_runtime_dtype(vla) == vla.quantization.runtime_dtype(pro_installed=pro)

    # The bug: Pro budget 7.0 + 5.5 = 12.5 GB "fits" a 16 GB card.
    assert assert_vla_reward_fits(vla, reward, 16.0, pro_installed=True) == pytest.approx(12.5)

    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "bf16")
    dtype = resolved_runtime_dtype(vla)
    assert dtype == QuantizationDtype.BF16
    assert vla.active_min_vram_gb(pro_installed=True, dtype=dtype) == 16.6
    with pytest.raises(ROSGPUMemoryError, match=r"16\.60 GB @ bf16"):
        assert_vla_reward_fits(vla, reward, 16.0, pro_installed=True, vla_dtype=dtype)

    # The canonical nf4 token maps back onto the schema's int4 key.
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "nf4")
    assert resolved_runtime_dtype(vla) == QuantizationDtype.INT4

    # A dtype the rSkill does not ship (neither its default nor a variant) is
    # refused before any VRAM budgeting (ADR-0139), including tokens the schema
    # has no dtype for.
    for token in ("fp16", "q3_k"):
        monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, token)
        with pytest.raises(ROSConfigError, match=f"does not ship dtype '{token}'"):
            resolved_runtime_dtype(vla)

    # A resolved dtype with no declared size is still refused, not budgeted at 0.
    unsized = vla.model_copy(update={"min_vram_gb": {QuantizationDtype.INT4: 7.0}})
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "bf16")
    with pytest.raises(ROSConfigError, match="VLA bf16"):
        assert_vla_reward_fits(
            unsized, reward, 80.0, pro_installed=True, vla_dtype=resolved_runtime_dtype(unsized)
        )


def test_resolved_dtype_reads_policy_extras_like_the_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``spec=None`` is the deploy runner's spec: ``policy_extras["dtype"]`` overrides."""
    monkeypatch.delenv(QUANTIZATION_DTYPE_ENV, raising=False)
    vla = load_rskill_manifest("rskills/rskill-internvla_n1-mobile_base-vln")
    pinned = vla.model_copy(update={"policy_extras": {**vla.policy_extras, "dtype": "bf16"}})
    assert resolved_runtime_dtype(pinned) == QuantizationDtype.BF16
    assert resolved_runtime_dtype(vla, _spec("rskill-internvla_n1-mobile_base-vln")) == (
        resolved_runtime_dtype(vla)
    )


def test_pro_dtype_must_be_a_quantization_dtype() -> None:
    with pytest.raises(ValueError, match="pro_dtype"):
        QuantizationConfig(dtype="bf16", extra={"pro_dtype": "nf4"})
    # A non-string is a clean validation error, not a TypeError from the set lookup.
    with pytest.raises(ValueError, match="pro_dtype"):
        QuantizationConfig(dtype="bf16", extra={"pro_dtype": ["int4"]})


def test_gr00t_manifests_declare_the_runtime_dtype() -> None:
    """`quantization.dtype` is what runs unpacked; the NF4 pack is the int4 variant."""
    for skill, default in (
        ("gr00t-n17-libero", QuantizationDtype.FP32),
        ("gr00t-n17-b1k-turning-on-radio", QuantizationDtype.BF16),
    ):
        quant = load_rskill_manifest(f"rskills/{skill}").quantization
        assert quant.dtype is default
        assert set(quant.variants) == {QuantizationDtype.INT4}
        assert quant.pro_default is QuantizationDtype.INT4
        assert quant.extra["stored_dtype"] == "bf16"


def test_env_override_reaches_every_family() -> None:
    """One env var turns packing off for an in-process and a sidecar family."""
    import os

    os.environ[QUANTIZATION_DTYPE_ENV] = "bf16"
    try:
        in_process = plan_quantization(
            _spec("pi05-libero-int8"), load_rskill_manifest("rskills/pi05-libero-int8")
        )
        sidecar = plan_quantization(
            _spec("rldx1-ft-libero-nf4"),
            load_rskill_manifest("rskills/rldx1-ft-libero-nf4"),
            default="nf4",
        )
    finally:
        del os.environ[QUANTIZATION_DTYPE_ENV]

    for plan in (in_process, sidecar):
        assert plan.dtype == "bf16"
        assert plan.quantize is False
        assert plan.source == "env"


def test_env_beats_spec_extra_beats_manifest() -> None:
    """Precedence is env > spec.extra > manifest > adapter default."""
    import os

    manifest = load_rskill_manifest("rskills/pi05-libero-int8")
    spec_bf16 = VLASpec(
        id="pi05", weights_uri="rskills/pi05-libero-int8", device="auto", extra={"dtype": "bf16"}
    )
    assert plan_quantization(spec_bf16, manifest).source == "spec_extra"

    os.environ[QUANTIZATION_DTYPE_ENV] = "int8"
    try:
        plan = plan_quantization(spec_bf16, manifest)
    finally:
        del os.environ[QUANTIZATION_DTYPE_ENV]
    assert (plan.dtype, plan.source) == ("int8", "env")

    expected_source = "manifest_pro" if pro_quantization_installed() else "manifest"
    assert plan_quantization(_spec("pi05-libero-int8"), manifest).source == expected_source
    bare = VLASpec(id="x", weights_uri="r", device="auto", extra={})
    assert plan_quantization(bare, None, default="nf4").source == "default"

    unset = plan_quantization(bare, None)
    assert (unset.dtype, unset.quantize, unset.source) == (None, False, "unset")


def test_int4_normalises_to_the_token_sidecars_accept(monkeypatch: pytest.MonkeyPatch) -> None:
    """`tools/behavior_groot_sidecar.py` argparse only accepts none/nf4/int8."""
    manifest = load_rskill_manifest("rskills/rldx1-ft-libero-nf4")
    assert QuantizationDtype.INT4 in manifest.quantization.variants
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "int4")
    assert plan_quantization(_spec("rldx1-ft-libero-nf4"), manifest).dtype == "nf4"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("int4", "nf4"),
        ("4bit", "nf4"),
        ("NF4", "nf4"),
        ("BF16", "bf16"),
        ("none", "none"),
        ("", "none"),
    ],
)
def test_canonical_tokens(raw: str, expected: str) -> None:
    assert canonical_quant_token(raw) == expected


def test_unset_is_distinct_from_none() -> None:
    """`None` means nobody declared one; `"none"` means do not quantize."""
    assert canonical_quant_token(None) is None
    assert canonical_quant_token("none") == "none"


def test_packing_knobs_live_on_the_manifest() -> None:
    """quantize_scope / nf4_min_params read from quantization.extra."""
    b1k = load_rskill_manifest("rskills/gr00t-n17-b1k-turning-on-radio")
    assert quantization_extra(b1k) == {
        "stored_dtype": "bf16",
        "quantize_scope": "model",
        "nf4_min_params": 1000000,
    }

    # A skill that declares none gets an empty map, not an error.
    assert quantization_extra(load_rskill_manifest("rskills/pi05-libero-int8")) == {}
    assert quantization_extra(None) == {}


def test_typed_spec_quantization_beats_untyped_extra() -> None:
    """`VLASpec.quantization` is read, between the env var and `extra["dtype"]`."""
    manifest = load_rskill_manifest("rskills/pi05-libero-int8")
    spec = VLASpec(
        id="pi05",
        weights_uri="rskills/pi05-libero-int8",
        quantization=QuantizationConfig(dtype=QuantizationDtype.INT8),
        extra={"dtype": "bf16"},
    )
    plan = plan_quantization(spec, manifest)
    assert (plan.dtype, plan.source) == ("int8", "spec_quantization")


def test_unsupported_dtype_raises_naming_family_and_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MolmoAct2 has no int8 path: the request fails instead of loading bf16.

    The shipped manifest declares variants, so the resolver already refuses int8; a
    manifest without variants (free overrides) reaches the adapter's own check.
    """
    from openral_core import QuantizationConfig

    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "int8")
    manifest = load_rskill_manifest("rskills/molmoact2-libero-nf4")
    legacy = manifest.model_copy(update={"quantization": QuantizationConfig(dtype="bf16")})
    plan = plan_quantization(_spec("molmoact2-libero-nf4"), legacy)
    with pytest.raises(ROSConfigError, match=r"molmoact2 cannot load dtype 'int8' \(from env\)"):
        require_supported_dtype(
            plan, frozenset({"nf4", "bf16", "fp16", "fp32", "none"}), "molmoact2"
        )
    # The adapter default (plan unset) is always accepted.
    monkeypatch.delenv(QUANTIZATION_DTYPE_ENV)
    bare = VLASpec(id="x", weights_uri="r")
    require_supported_dtype(plan_quantization(bare, None), frozenset({"fp32"}), "act")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("int4", "nf4"), ("bf16", "none"), ("none", "none")],
)
def test_sidecar_token_maps_bf16_onto_unquantized_mode(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: str
) -> None:
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, raw)
    plan = plan_quantization(_spec("lingbot-vla-4b-robotwin"), None)
    assert sidecar_quant_token(plan, frozenset({"none", "nf4"}), "lingbot_vla2") == expected


def test_sidecar_token_rejects_what_the_sidecar_cannot_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LingBot's argparse has no int8 choice; it used to crash the sidecar boot."""
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "int8")
    plan = plan_quantization(_spec("lingbot-vla-4b-robotwin"), None)
    with pytest.raises(ROSConfigError, match="lingbot_vla2 cannot load dtype 'int8'"):
        sidecar_quant_token(plan, frozenset({"none", "nf4"}), "lingbot_vla2")
