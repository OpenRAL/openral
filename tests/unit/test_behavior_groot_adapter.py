"""BEHAVIOR-1K GR00T rSkill and adapter contract."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from openral_core import VLASpec
from openral_core.exceptions import ROSConfigError
from openral_rskill.loader import load_rskill_manifest
from openral_rskill.quantization_gate import pro_quantization, pro_quantization_installed
from openral_sim.policies import behavior_groot

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RSKILL = _REPO_ROOT / "rskills" / "gr00t-n17-b1k-turning-on-radio"


@pytest.fixture(autouse=True)
def _sidecar_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests cover the sidecar runtime; a shell-exported override must not reroute them."""
    from openral_sim.policies.behavior_groot_inprocess import RUNTIME_ENV

    monkeypatch.delenv(RUNTIME_ENV, raising=False)


def test_behavior_groot_rskill_manifest_loads() -> None:
    manifest = load_rskill_manifest(str(_RSKILL))
    # Its own registered family (not a hidden `implementation` switch inside
    # `gr00t`), so the dependency probe and the dispatch agree.
    assert manifest.model_family == "gr00t_b1k"
    assert "implementation" not in manifest.policy_extras
    assert manifest.license == "nvidia_open_model"
    assert manifest.is_commercial_use_allowed
    assert manifest.state_contract is not None
    assert manifest.state_contract.dim == 61
    assert manifest.action_contract is not None
    assert manifest.action_contract.dim == 23
    # Packing knobs live under `quantization.extra`, not `policy_extras`: one
    # home shared with the GR00T and RLDX families.
    assert manifest.quantization.extra["quantize_scope"] == "model"
    assert manifest.quantization.extra["nf4_min_params"] == 1_000_000
    # ADR-0139: the open default runs the checkpoint as stored (bf16); NF4 at
    # load is the int4 variant, which is what Pro loads.
    assert manifest.quantization.dtype.value == "bf16"
    assert set(manifest.quantization.variants) == {"int4"}
    assert manifest.quantization.pro_default is not None
    assert manifest.quantization.pro_default.value == "int4"
    assert manifest.quantization.extra["stored_dtype"] == "bf16"


def test_behavior_wire_observation_preserves_official_payload() -> None:
    raw = {
        "robot_r1::proprio": np.zeros(61, dtype=np.float32),
        "robot_r1::robot_r1:zed_link:Camera:0::rgb": np.zeros((8, 8, 3), dtype=np.uint8),
    }
    wire = behavior_groot._behavior_wire_observation(
        {"behavior_raw": raw},
        instruction="turn on the radio",
    )
    assert wire["robot_r1::proprio"] is raw["robot_r1::proprio"]
    assert wire["openral_instruction"] == "turn on the radio"


def test_behavior_wire_observation_builds_from_canonical_fields() -> None:
    images = {
        "head": np.zeros((8, 8, 3), dtype=np.uint8),
        "left_wrist": np.zeros((8, 8, 3), dtype=np.uint8),
        "right_wrist": np.zeros((8, 8, 3), dtype=np.uint8),
    }
    wire = behavior_groot._behavior_wire_observation(
        {"images": images, "state": np.zeros(61, dtype=np.float32)},
        instruction="turn on the radio",
    )
    assert np.asarray(wire["robot_r1::proprio"]).shape == (61,)
    for key in behavior_groot._CAMERA_KEYS.values():
        assert np.asarray(wire[key]).shape == (8, 8, 3)


def test_behavior_sidecar_python_error_has_setup_hint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing" / "python"
    monkeypatch.setenv(behavior_groot._SIDECAR_PYTHON_ENV, str(missing))
    with pytest.raises(ROSConfigError, match=r"Python 3\.10"):
        behavior_groot._sidecar_python()


def test_behavior_checkpoint_env_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manifest = load_rskill_manifest(str(_RSKILL))
    checkpoint = tmp_path / "checkpoint"
    monkeypatch.setenv(behavior_groot._CHECKPOINT_ENV, str(checkpoint))
    assert behavior_groot._checkpoint_path(manifest) == checkpoint


def test_behavior_policy_ports_are_stable_and_config_specific() -> None:
    def port(task: str = "turning_on_radio", quant: str = "nf4") -> int:
        return behavior_groot._policy_default_port(
            task, "/checkpoint", quant, "temporal_ensemble", 1_000_000
        )

    assert port() == port()
    assert behavior_groot._PORT_MIN <= port() < behavior_groot._PORT_MAX
    assert port() != port(task="cleaning_a_table")
    # A quantization change must land on a different port so an A/B rerun can
    # never silently adopt the still-running sidecar quantized the old way.
    assert port() != port(quant="int8")


def test_gr00t_b1k_factory_dispatches_behavior_sidecar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openral_sim.policies import gr00t

    sentinel = object()
    monkeypatch.setattr(
        behavior_groot,
        "build_behavior_groot_policy",
        lambda _env, _manifest, _extra: sentinel,
    )
    env = SimpleNamespace(
        vla=VLASpec(id="gr00t_b1k", weights_uri=str(_RSKILL)),
        scene=SimpleNamespace(cameras=["head", "left_wrist", "right_wrist"]),
    )
    assert gr00t._build_gr00t_b1k(env) is sentinel


@pytest.mark.skipif(
    not pro_quantization_installed(), reason="needs OpenRAL Pro quantization (ADR-0123)"
)
def test_gr00t_b1k_factory_reports_missing_organizer_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from openral_sim.policies import gr00t

    monkeypatch.setenv(behavior_groot._CHECKPOINT_ENV, str(tmp_path / "missing-checkpoint"))
    monkeypatch.setenv(behavior_groot._AUTO_SPAWN_ENV, "1")
    env = SimpleNamespace(
        vla=VLASpec(id="gr00t_b1k", weights_uri=str(_RSKILL)),
        scene=SimpleNamespace(cameras=["head", "left_wrist", "right_wrist"]),
    )
    with pytest.raises(ROSConfigError, match="checkpoint not found"):
        gr00t._build_gr00t_b1k(env)


def test_bf16_override_maps_to_the_sidecars_unquantized_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`OPENRAL_QUANTIZATION_DTYPE=bf16` loads the stored bf16 checkpoint.

    The sidecar CLI only accepts ("none", "nf4", "int8") and its "none" mode
    loads the checkpoint as stored (bf16), so bf16 maps onto "none". A raw
    "bf16" reaching argparse would be a `SystemExit(2)`.
    """
    from openral_sim._quantization import QUANTIZATION_DTYPE_ENV

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    sidecar_python = tmp_path / "python"
    sidecar_python.touch()
    monkeypatch.setenv(behavior_groot._CHECKPOINT_ENV, str(checkpoint))
    monkeypatch.setenv(behavior_groot._SIDECAR_PYTHON_ENV, str(sidecar_python))
    monkeypatch.setenv(behavior_groot._AUTO_SPAWN_ENV, "1")
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "bf16")

    captured: dict[str, object] = {}

    class _StubClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def connect(self) -> None:
            pass

    monkeypatch.setattr(behavior_groot, "SidecarClient", _StubClient)

    manifest = load_rskill_manifest(str(_RSKILL))
    env_cfg = SimpleNamespace(vla=VLASpec(id="gr00t_b1k", weights_uri=str(_RSKILL)))
    behavior_groot.build_behavior_groot_policy(env_cfg, manifest, {})

    launch_argv = captured["launch_argv"]
    assert isinstance(launch_argv, list)
    assert "--quantization" in launch_argv
    argv = list(launch_argv)
    assert argv[argv.index("--quantization") + 1] == "none"


@pytest.mark.parametrize(
    ("host", "named"),
    [("127.0.0.1", True), ("localhost", True), ("192.0.2.7", True), ("127.0.0.1", False)],
)
def test_the_client_asks_for_the_checkpoint_folder_on_this_host(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: str, named: bool, events_of: Any
) -> None:
    """Two checkpoints of one task were taken for each other on a port that was set by hand."""
    from openral_sim._quantization import QUANTIZATION_DTYPE_ENV

    events = events_of("openral_sim.policies.behavior_groot._log")
    asked: dict[str, object] = {}

    class _StubClient:
        def __init__(self, **kwargs: object) -> None:
            asked.update(kwargs["expected_identity"])  # type: ignore[call-overload]  # reason: a dict

        def connect(self) -> None:
            pass

    monkeypatch.setattr(behavior_groot, "SidecarClient", _StubClient)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "real").mkdir()
    (tmp_path / "checkpoint").symlink_to("real")
    if named:
        monkeypatch.setenv(behavior_groot._CHECKPOINT_ENV, "checkpoint")
    else:
        monkeypatch.delenv(behavior_groot._CHECKPOINT_ENV, raising=False)
    monkeypatch.setenv(behavior_groot._AUTO_SPAWN_ENV, "0")
    monkeypatch.setenv(behavior_groot._HOST_ENV, host)
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "bf16")
    env_cfg = SimpleNamespace(vla=VLASpec(id="gr00t_b1k", weights_uri=str(_RSKILL)))
    behavior_groot.build_behavior_groot_policy(env_cfg, load_rskill_manifest(str(_RSKILL)), {})
    # Another host has folders of its own, and an operator's sidecar may be in a container.
    here = None if host.startswith("192") or not named else str(tmp_path / "real")
    assert asked.get("checkpoint") == here
    assert [event["event"] for event in events] == (
        [] if here else ["behavior_groot.checkpoint_unverified"]
    )


def test_required_signatures_refuse_before_the_sidecar_loads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The sidecar loads the checkpoint itself, so the provenance gate runs in the adapter."""
    from openral_sim._quantization import QUANTIZATION_DTYPE_ENV

    monkeypatch.setenv(behavior_groot._CHECKPOINT_ENV, str(tmp_path))
    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "bf16")
    monkeypatch.setenv("OPENRAL_REQUIRE_SIGNED_SKILLS", "1")
    manifest = load_rskill_manifest(str(_RSKILL))
    env_cfg = SimpleNamespace(vla=VLASpec(id="gr00t_b1k", weights_uri=str(_RSKILL)))
    with pytest.raises(ROSConfigError, match="OPENRAL_REQUIRE_SIGNED_SKILLS"):
        behavior_groot.build_behavior_groot_policy(env_cfg, manifest, {})


def test_precision_the_sidecar_cannot_load_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """fp32 is not shipped (bf16 + int4 variant); it must fail loudly, not collapse to "none"."""
    from openral_sim._quantization import QUANTIZATION_DTYPE_ENV

    monkeypatch.setenv(QUANTIZATION_DTYPE_ENV, "fp32")
    manifest = load_rskill_manifest(str(_RSKILL))
    env_cfg = SimpleNamespace(vla=VLASpec(id="gr00t_b1k", weights_uri=str(_RSKILL)))
    with pytest.raises(ROSConfigError, match="does not ship dtype 'fp32'"):
        behavior_groot.build_behavior_groot_policy(env_cfg, manifest, {})


def test_sidecar_parses_int8_quantization() -> None:
    # The sidecar CLI is the adapter's argv contract: `quantization` from
    # policy_extras is forwarded verbatim, so every advertised choice must parse.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "behavior_groot_sidecar", _REPO_ROOT / "tools" / "behavior_groot_sidecar.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = ["--checkpoint", str(_RSKILL), "--quantization", "int8"]
    # Sub-16-bit needs OpenRAL Pro: the adapter passes Pro's config (ADR-0123).
    with pytest.raises(SystemExit, match="OpenRAL Pro"):
        module._parse_args(base)
    with_config = [*base, "--quantization-config", '{"load_in_8bit": true}']
    # ...and the path of Pro's sidecar rewrites file (ADR-0123 step 3).
    with pytest.raises(SystemExit, match="--pro-quant-module"):
        module._parse_args(with_config)
    if not pro_quantization_installed():
        pytest.skip("needs OpenRAL Pro quantization (ADR-0123)")
    pro = pro_quantization(what="test")
    args = module._parse_args([*with_config, "--pro-quant-module", pro.sidecar_module_path()])
    assert args.quantization == "int8"
    assert args.nf4_min_params == 4_000_000


@pytest.mark.parametrize(
    ("mode", "config", "match"),
    [
        ("int8", "not json", "not valid JSON"),
        ("int8", '{"load_in_4bit": true}', "does not describe int8"),
        ("nf4", '{"load_in_8bit": true}', "does not describe nf4"),
        ("nf4", "[]", "does not describe nf4"),
    ],
)
def test_sidecar_refuses_a_malformed_or_mismatched_pro_config(
    mode: str, config: str, match: str
) -> None:
    # A non-empty --quantization-config is not enough: it must be Pro's kwargs
    # for the requested mode (ADR-0123).
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "behavior_groot_sidecar", _REPO_ROOT / "tools" / "behavior_groot_sidecar.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = ["--checkpoint", str(_RSKILL), "--quantization", mode, "--quantization-config", config]
    with pytest.raises(SystemExit, match=match):
        module._parse_args(argv)
