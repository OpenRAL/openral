"""Unit tests for rSkill loader — no network, no GPU required.

The HF Hub network boundary is doubled with a recording fake (CLAUDE.md §1.11);
the local JSON registry is written to a pytest tmp_path so tests are fully isolated.

Covers: from_yaml/from_pretrained happy paths, _check_license per license posture,
list_installed/uninstall registry ops, check_capabilities/check_sensors/
check_compatibility, InstalledRSkillEntry round-trip, and __repr__.
"""

from __future__ import annotations

import contextlib
import json
import os
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from openral_core.exceptions import ROSCapabilityMismatch, ROSConfigError, ROSRuntimeError
from openral_core.schemas import (
    ActuatorRequirement,
    ControlMode,
    ControlModeSemantics,
    EmbodimentKind,
    IntrinsicsPinhole,
    JointSpec,
    JointType,
    QuantizationConfig,
    QuantizationDtype,
    RobotCapabilities,
    RobotDescription,
    RSkillAction,
    RSkillLatencyBudget,
    RSkillLicensePosture,
    RSkillManifest,
    RSkillProcessors,
    RSkillRuntime,
    SafetyEnvelope,
    SensorModality,
    SensorRequirement,
    SensorSpec,
)
from openral_rskill.loader import (
    InstalledRSkillEntry,
    resolve_rskill_to_hf_with_revision,
    rSkill,
    validate_skill_ref,
)

_DEFAULT_ACTUATORS: list[ActuatorRequirement] = [
    ActuatorRequirement(
        kind=ControlMode.JOINT_POSITION,
        control_mode_semantics=ControlModeSemantics(mode="absolute"),
    ),
]


def _default_processors(repo: str = "test/skill") -> RSkillProcessors:
    """Modern lerobot families require an explicit processors block.

    Test fixtures construct manifests against synthetic ``hf://test/...``
    URIs; we just need shape-valid per-file URIs (the loader doesn't
    download in these tests).
    """
    return RSkillProcessors(
        preprocessor_uri=f"hf://{repo}/policy_preprocessor.json",
        postprocessor_uri=f"hf://{repo}/policy_postprocessor.json",
    )


# ── Helpers ────────────────────────────────────────────────────────────────────

_APACHE_YAML = textwrap.dedent("""\
    name: test/rskill-alpha
    version: "0.2.0"
    license: apache-2.0
    role: s1
    kind: vla
    model_family: smolvla
    embodiment_tags: [so100_follower]
    runtime: pytorch
    weights_uri: "hf://test/rskill-alpha"
    chunk_size: 16
    latency_budget:
      per_chunk_ms: 500.0
    actuators_required:
      - kind: joint_position
        control_mode_semantics: {mode: absolute}
    processors:
      preprocessor_uri: "hf://test/rskill-alpha/policy_preprocessor.json"
      postprocessor_uri: "hf://test/rskill-alpha/policy_postprocessor.json"
    description: "Loader-test rSkill fixture (apache-2.0)."
    actions:
      - generalist
""")

# franka_panda: V1 closed embodiment_tags to the in-tree set, so this fixture
# exercises the NVIDIA license guard on an in-tree tag.
_NVIDIA_YAML = textwrap.dedent("""\
    name: test/rskill-groot
    version: "1.0.0"
    license: nvidia_non_commercial
    role: s1
    kind: vla
    model_family: pi05
    embodiment_tags: [franka_panda]
    runtime: tensorrt
    weights_uri: "hf://nvidia/gr00t-n1"
    chunk_size: 32
    latency_budget:
      per_chunk_ms: 200.0
    actuators_required:
      - kind: joint_position
        control_mode_semantics: {mode: absolute}
    processors:
      preprocessor_uri: "hf://nvidia/gr00t-n1/policy_preprocessor.json"
      postprocessor_uri: "hf://nvidia/gr00t-n1/policy_postprocessor.json"
    description: "Loader-test rSkill fixture (NVIDIA non-commercial license guard)."
    actions:
      - generalist
""")

_PROPRIETARY_YAML = textwrap.dedent("""\
    name: test/rskill-helix
    version: "0.1.0"
    license: proprietary
    role: s1
    kind: vla
    model_family: pi05
    embodiment_tags: [franka_panda]
    runtime: pytorch
    weights_uri: "hf://aaeon/helix"
    chunk_size: 32
    latency_budget:
      per_chunk_ms: 300.0
    actuators_required:
      - kind: joint_position
        control_mode_semantics: {mode: absolute}
    processors:
      preprocessor_uri: "hf://aaeon/helix/policy_preprocessor.json"
      postprocessor_uri: "hf://aaeon/helix/policy_postprocessor.json"
    description: "Loader-test rSkill fixture (proprietary license posture)."
    actions:
      - generalist
""")


def _write_yaml(tmp_path: Path, content: str, name: str = "rskill.yaml") -> Path:
    """Write content to a yaml file in tmp_path and return the path."""
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


def _make_entry(repo_id: str = "test/rskill-alpha") -> InstalledRSkillEntry:
    return InstalledRSkillEntry(
        repo_id=repo_id,
        version="0.2.0",
        revision=None,
        local_dir="/tmp/skills/test-skill-alpha",
        manifest_path="/tmp/skills/test-skill-alpha/rskill.yaml",
        license="apache-2.0",
        role="s1",
        kind="vla",
        embodiment_tags=["so100_follower"],
        installed_at="2026-01-01T00:00:00+00:00",
    )


# ── from_yaml ─────────────────────────────────────────────────────────────────


class TestFromYaml:
    def test_happy_path_apache(self, tmp_path: Path) -> None:
        """from_yaml loads and validates an Apache-licensed manifest."""
        p = _write_yaml(tmp_path, _APACHE_YAML)
        pkg = rSkill.from_yaml(p)
        assert pkg.manifest.name == "test/rskill-alpha"
        assert pkg.manifest.version == "0.2.0"
        assert pkg.manifest.license is RSkillLicensePosture.APACHE_2_0
        assert pkg.local_dir == tmp_path

    def test_local_dir_defaults_to_yaml_parent(self, tmp_path: Path) -> None:
        """local_dir defaults to the directory that contains rskill.yaml."""
        p = _write_yaml(tmp_path, _APACHE_YAML)
        pkg = rSkill.from_yaml(p)
        assert pkg.local_dir == tmp_path

    def test_local_dir_override(self, tmp_path: Path) -> None:
        """local_dir can be overridden via the local_dir kwarg."""
        p = _write_yaml(tmp_path, _APACHE_YAML)
        override = tmp_path / "weights"
        pkg = rSkill.from_yaml(p, local_dir=override)
        assert pkg.local_dir == override

    def test_nvidia_blocks_commercial_in_from_yaml(self, tmp_path: Path) -> None:
        """from_yaml must still raise for NVIDIA non-commercial in a commercial context."""
        p = _write_yaml(tmp_path, _NVIDIA_YAML)
        with pytest.raises(ROSConfigError, match="non-commercial"):
            rSkill.from_yaml(p)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        """from_yaml must raise FileNotFoundError when the path does not exist."""
        with pytest.raises(FileNotFoundError):
            rSkill.from_yaml(tmp_path / "nonexistent.yaml")


# ── provenance guard (signatures unverified) ──────────────────────────────────


class TestProvenanceGuard:
    """Signature verification is not yet implemented; the loader must warn and
    must fail closed when the operator demands verified provenance."""

    def test_loads_unverified_by_default(self, tmp_path: Path) -> None:
        """Without the env, an unverified skill still loads (back-compat)."""
        p = _write_yaml(tmp_path, _APACHE_YAML)
        pkg = rSkill.from_yaml(p)  # must not raise
        assert pkg.manifest.name == "test/rskill-alpha"

    def test_require_signed_fails_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OPENRAL_REQUIRE_SIGNED_SKILLS=1 refuses to load unverified skills."""
        monkeypatch.setenv("OPENRAL_REQUIRE_SIGNED_SKILLS", "1")
        p = _write_yaml(tmp_path, _APACHE_YAML)
        with pytest.raises(ROSConfigError, match="signature verification is not yet"):
            rSkill.from_yaml(p)

    def test_require_signed_off_value_still_loads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only the exact string '1' fails closed; other values do not."""
        monkeypatch.setenv("OPENRAL_REQUIRE_SIGNED_SKILLS", "0")
        p = _write_yaml(tmp_path, _APACHE_YAML)
        pkg = rSkill.from_yaml(p)  # must not raise
        assert pkg.manifest.name == "test/rskill-alpha"

    def test_require_signed_fails_closed_on_adapter_weight_resolution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Sim/behavior adapters resolve weights without ``from_pretrained``.

        ``resolve_rskill_to_hf_with_revision`` is the shared boundary every
        adapter (ACT, SmolVLA, XR-1, ``behavior serve``…) routes through before
        loading a checkpoint, so it must honour the same fail-closed switch —
        including on a manifest already in the in-process cache.
        """
        ref = str(Path(__file__).resolve().parents[2] / "rskills" / "act-libero")
        resolve_rskill_to_hf_with_revision(ref)  # warm the manifest cache
        monkeypatch.setenv("OPENRAL_REQUIRE_SIGNED_SKILLS", "1")
        with pytest.raises(ROSConfigError, match="signature verification is not yet"):
            resolve_rskill_to_hf_with_revision(ref)


# ── resolve_rskill_to_hf_with_revision (H4) ───────────────────────────────────


class TestResolveToHfWithRevision:
    """A pinned ``@<sha>`` must be split into the revision so loaders can pass it
    to from_pretrained/snapshot_download instead of gluing it onto the repo id
    where HF drops it (security audit 2026-06, H4)."""

    def test_unpinned_hf_returns_none_revision(self, tmp_path: Path) -> None:
        p = _write_yaml(tmp_path, _APACHE_YAML)
        repo_id, revision = resolve_rskill_to_hf_with_revision(str(p))
        assert repo_id == "test/rskill-alpha"
        assert revision is None

    def test_pinned_hf_splits_revision(self, tmp_path: Path) -> None:
        pinned = _APACHE_YAML.replace(
            'weights_uri: "hf://test/rskill-alpha"',
            'weights_uri: "hf://test/rskill-alpha@d34db33fc0ffee"',
        )
        p = _write_yaml(tmp_path, pinned)
        repo_id, revision = resolve_rskill_to_hf_with_revision(str(p))
        assert repo_id == "test/rskill-alpha"
        assert revision == "d34db33fc0ffee"


# ── from_pretrained (mocked HF Hub) ───────────────────────────────────────────


class _FakeHub:
    """Recording fake for the HF network boundary (CLAUDE.md §1.11).

    ``hf_hub_download`` resolves ``rskill.yaml`` to a real on-disk manifest
    written under tmp_path; ``snapshot_download`` returns the weights dir.
    Both record their kwargs so tests assert on what reached the boundary
    (real observable state, not mock call-bookkeeping), and either can be
    armed to raise the way the real Hub does on a network error.
    """

    def __init__(
        self,
        manifest_path: Path,
        snapshot_dir: Path,
        *,
        download_error: Exception | None = None,
    ) -> None:
        self._manifest_path = manifest_path
        self._snapshot_dir = snapshot_dir
        self._download_error = download_error
        self.download_calls: list[dict[str, object]] = []
        self.snapshot_calls: list[dict[str, object]] = []

    def hf_hub_download(self, *, repo_id: str, filename: str, **kwargs: object) -> str:
        self.download_calls.append({"repo_id": repo_id, "filename": filename, **kwargs})
        if self._download_error is not None:
            raise self._download_error
        return str(self._manifest_path)

    def snapshot_download(self, *, repo_id: str, **kwargs: object) -> str:
        self.snapshot_calls.append({"repo_id": repo_id, **kwargs})
        return str(self._snapshot_dir)


@contextlib.contextmanager
def _patch_hub(hub: _FakeHub) -> Iterator[None]:
    """Route the loader's ``from huggingface_hub import …`` at its boundary."""
    with (
        patch("huggingface_hub.hf_hub_download", new=hub.hf_hub_download),
        patch("huggingface_hub.snapshot_download", new=hub.snapshot_download),
    ):
        yield


class TestFromPretrained:
    def _fake_hub(self, tmp_path: Path, yaml_content: str = _APACHE_YAML) -> _FakeHub:
        manifest_file = _write_yaml(tmp_path, yaml_content)
        return _FakeHub(manifest_file, tmp_path)

    def _patch(self, hub: _FakeHub) -> Any:
        return _patch_hub(hub)

    def test_happy_path(self, tmp_path: Path) -> None:
        """from_pretrained returns rSkill with correct manifest on success."""
        reg = tmp_path / "rskills.json"
        hub = self._fake_hub(tmp_path)
        with self._patch(hub):
            pkg = rSkill.from_pretrained("test/rskill-alpha", registry_path=reg)
        assert pkg.manifest.name == "test/rskill-alpha"
        assert pkg.local_dir == tmp_path

    def test_registers_in_json(self, tmp_path: Path) -> None:
        """from_pretrained writes an entry to the JSON registry."""
        reg = tmp_path / "reg" / "rskills.json"
        hub = self._fake_hub(tmp_path)
        with self._patch(hub):
            rSkill.from_pretrained("test/rskill-alpha", registry_path=reg)
        entries = rSkill.list_installed(registry_path=reg)
        assert len(entries) == 1
        assert entries[0].repo_id == "test/rskill-alpha"

    def test_missing_huggingface_hub_raises_ros_config_error(self, tmp_path: Path) -> None:
        """from_pretrained must raise ROSConfigError when huggingface_hub is absent."""
        import sys

        saved = sys.modules.get("huggingface_hub")
        sys.modules["huggingface_hub"] = None  # type: ignore[assignment]
        try:
            with pytest.raises(ROSConfigError, match="huggingface_hub"):
                rSkill.from_pretrained("test/rskill-alpha")
        finally:
            if saved is not None:
                sys.modules["huggingface_hub"] = saved
            else:
                del sys.modules["huggingface_hub"]

    def test_a_network_error_is_a_runtime_error(self, tmp_path: Path) -> None:
        """A download error that may clear by itself is ROSRuntimeError, never a config error.

        A config error retires the skill; a Hub outage must not.
        """
        hub = _FakeHub(
            tmp_path / "unused.yaml",
            tmp_path,
            download_error=RuntimeError("connection refused"),
        )
        with (
            self._patch(hub),
            pytest.raises(ROSRuntimeError, match=r"Failed to download rskill\.yaml"),
        ):
            rSkill.from_pretrained("test/rskill-alpha")

    def test_a_missing_repo_is_a_config_error(self, tmp_path: Path) -> None:
        """A repo the Hub does not have (a recorded reply) is ROSConfigError."""
        from tests.unit.fakes.fake_hf_hub_responses import hub_error

        hub = _FakeHub(
            tmp_path / "unused.yaml", tmp_path, download_error=hub_error("repo_not_found")
        )
        with (
            self._patch(hub),
            pytest.raises(ROSConfigError, match="missing on the Hub: RepositoryNotFoundError"),
        ):
            rSkill.from_pretrained("test/rskill-alpha")

    def test_revision_is_passed_through(self, tmp_path: Path) -> None:
        """from_pretrained forwards revision= to both HF Hub calls."""
        reg = tmp_path / "rskills.json"
        hub = self._fake_hub(tmp_path)
        with self._patch(hub):
            rSkill.from_pretrained("test/rskill-alpha", revision="deadbeef", registry_path=reg)
        assert [c["revision"] for c in hub.download_calls] == ["deadbeef"]
        assert all(c["revision"] == "deadbeef" for c in hub.snapshot_calls)

    def test_snapshot_is_pinned_to_the_commit_the_manifest_came_from(self, tmp_path: Path) -> None:
        """An unpinned install downloads the weights at the manifest's commit, not ``main`` again.

        ``hf_hub_download`` caches under ``snapshots/<commit>/``; a branch moving
        between the manifest fetch and the snapshot download must not swap in a
        manifest or weights that were never license- or gate-checked.
        """
        commit = "0123456789abcdef0123456789abcdef01234567"
        snapshot = tmp_path / "snapshots" / commit
        snapshot.mkdir(parents=True)
        hub = _FakeHub(_write_yaml(snapshot, _APACHE_YAML), snapshot)
        with self._patch(hub):
            rSkill.from_pretrained("test/rskill-alpha", registry_path=tmp_path / "rskills.json")
        assert [c["revision"] for c in hub.download_calls] == [None]
        assert [c["revision"] for c in hub.snapshot_calls] == [commit]


# ── License guard ──────────────────────────────────────────────────────────────


class TestCheckLicense:
    def _manifest_with_license(self, lic: RSkillLicensePosture) -> RSkillManifest:
        return RSkillManifest(
            name="test/skill",
            version="0.1.0",
            license=lic,
            role="s1",
            kind="vla",
            model_family="smolvla",
            embodiment_tags=["so100_follower"],
            weights_uri="hf://test/skill",
            chunk_size=16,
            latency_budget=RSkillLatencyBudget(per_chunk_ms=100.0),
            actuators_required=list(_DEFAULT_ACTUATORS),
            processors=_default_processors(),
            description="Loader-test rSkill fixture (license posture).",
            actions=[RSkillAction.GENERALIST],
        )

    def test_apache_always_passes(self) -> None:
        """Apache-2.0 must never raise regardless of commercial_use flag."""
        m = self._manifest_with_license(RSkillLicensePosture.APACHE_2_0)
        rSkill._check_license(m, commercial_use=True)
        rSkill._check_license(m, commercial_use=False)

    def test_nvidia_blocks_commercial_use(self) -> None:
        """NVIDIA_NON_COMMERCIAL must raise when commercial_use=True and env not set."""
        m = self._manifest_with_license(RSkillLicensePosture.NVIDIA_NON_COMMERCIAL)
        env_backup = os.environ.pop("OPENRAL_ALLOW_NONCOMMERCIAL", None)
        try:
            with pytest.raises(ROSConfigError, match="non-commercial"):
                rSkill._check_license(m, commercial_use=True)
        finally:
            if env_backup is not None:
                os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"] = env_backup

    def test_nvidia_passes_when_env_set(self) -> None:
        """NVIDIA_NON_COMMERCIAL must NOT raise when OPENRAL_ALLOW_NONCOMMERCIAL=1."""
        m = self._manifest_with_license(RSkillLicensePosture.NVIDIA_NON_COMMERCIAL)
        os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"] = "1"
        try:
            rSkill._check_license(m, commercial_use=True)  # must not raise
        finally:
            del os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"]

    def test_nvidia_passes_when_non_commercial_use(self) -> None:
        """NVIDIA_NON_COMMERCIAL must NOT raise when commercial_use=False."""
        m = self._manifest_with_license(RSkillLicensePosture.NVIDIA_NON_COMMERCIAL)
        env_backup = os.environ.pop("OPENRAL_ALLOW_NONCOMMERCIAL", None)
        try:
            rSkill._check_license(m, commercial_use=False)  # no raise
        finally:
            if env_backup is not None:
                os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"] = env_backup

    @pytest.mark.parametrize(
        "posture",
        [
            RSkillLicensePosture.PROPRIETARY,
            RSkillLicensePosture.UNKNOWN,
            RSkillLicensePosture.LLAMA_2,
        ],
    )
    def test_vendor_terms_and_unknown_are_refused_only_commercially(
        self, posture: RSkillLicensePosture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)
        m = self._manifest_with_license(posture)
        rSkill._check_license(m, commercial_use=False)
        with pytest.raises(ROSConfigError, match="OPENRAL_ALLOW_NONCOMMERCIAL=1"):
            rSkill._check_license(m, commercial_use=True)
        monkeypatch.setenv("OPENRAL_ALLOW_NONCOMMERCIAL", "1")
        rSkill._check_license(m, commercial_use=True)

    @pytest.mark.parametrize(
        ("skill", "license_id"),
        [("sam3-locator", "proprietary"), ("openvla-oft-simpler-widowx-nf4", "llama2")],
    )
    def test_opening_a_vendor_terms_manifest_asks_only_a_commercial_host(
        self, skill: str, license_id: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A research host opens these with a warning, as before; no acknowledgement needed."""
        monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)
        monkeypatch.delenv("OPENRAL_COMMERCIAL_DEPLOYMENT", raising=False)
        path = str(Path(__file__).resolve().parents[2] / "rskills" / skill / "rskill.yaml")
        rSkill.from_yaml(path)
        monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
        with pytest.raises(ROSConfigError, match=license_id):
            rSkill.from_yaml(path)

    @pytest.mark.parametrize("skill", ["pi05-libero-int8", "pi05-metal-pick-place"])
    def test_commercial_host_opens_gemma_weights(
        self, skill: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """pi0.5 under the Gemma terms needs no acknowledgement on a commercial host."""
        monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)
        monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
        root = Path(__file__).resolve().parents[2] / "rskills"
        rSkill.from_yaml(str(root / skill / "rskill.yaml"))

    def test_a_pi05_port_without_its_own_license_stays_restricted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The DAVIAN DROID port states no license: the posture is per checkpoint."""
        monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)
        monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
        root = Path(__file__).resolve().parents[2] / "rskills"
        with pytest.raises(ROSConfigError, match="permissive_research"):
            rSkill.from_yaml(str(root / "pi05-droid-jointpos-arena" / "rskill.yaml"))

    def test_rlwrld_blocks_commercial_use(self) -> None:
        """RLWRLD_NON_COMMERCIAL must raise when commercial_use=True and env not set."""
        m = self._manifest_with_license(RSkillLicensePosture.RLWRLD_NON_COMMERCIAL)
        env_backup = os.environ.pop("OPENRAL_ALLOW_NONCOMMERCIAL", None)
        try:
            with pytest.raises(ROSConfigError, match="non-commercial"):
                rSkill._check_license(m, commercial_use=True)
        finally:
            if env_backup is not None:
                os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"] = env_backup

    def test_rlwrld_passes_when_env_set(self) -> None:
        """RLWRLD_NON_COMMERCIAL must NOT raise when OPENRAL_ALLOW_NONCOMMERCIAL=1."""
        m = self._manifest_with_license(RSkillLicensePosture.RLWRLD_NON_COMMERCIAL)
        os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"] = "1"
        try:
            rSkill._check_license(m, commercial_use=True)  # must not raise
        finally:
            del os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"]

    def test_rlwrld_passes_when_non_commercial_use(self) -> None:
        """RLWRLD_NON_COMMERCIAL must NOT raise when commercial_use=False."""
        m = self._manifest_with_license(RSkillLicensePosture.RLWRLD_NON_COMMERCIAL)
        env_backup = os.environ.pop("OPENRAL_ALLOW_NONCOMMERCIAL", None)
        try:
            rSkill._check_license(m, commercial_use=False)  # no raise
        finally:
            if env_backup is not None:
                os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"] = env_backup

    def test_permissive_research_blocks_commercial_use(self) -> None:
        """PERMISSIVE_RESEARCH weights (e.g. π0.6) are non-commercial — must raise.

        Regression guard: the gate previously hard-blocked only NVIDIA_NON_COMMERCIAL.
        """
        m = self._manifest_with_license(RSkillLicensePosture.PERMISSIVE_RESEARCH)
        env_backup = os.environ.pop("OPENRAL_ALLOW_NONCOMMERCIAL", None)
        try:
            with pytest.raises(ROSConfigError, match="non-commercial"):
                rSkill._check_license(m, commercial_use=True)
        finally:
            if env_backup is not None:
                os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"] = env_backup

    def test_permissive_research_passes_when_env_set(self) -> None:
        """PERMISSIVE_RESEARCH must NOT raise when OPENRAL_ALLOW_NONCOMMERCIAL=1."""
        m = self._manifest_with_license(RSkillLicensePosture.PERMISSIVE_RESEARCH)
        os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"] = "1"
        try:
            rSkill._check_license(m, commercial_use=True)  # must not raise
        finally:
            del os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"]

    def test_nvidia_open_model_always_passes(self) -> None:
        """NVIDIA_OPEN_MODEL (GR00T N1.7+) permits commercial use — never raises."""
        m = self._manifest_with_license(RSkillLicensePosture.NVIDIA_OPEN_MODEL)
        env_backup = os.environ.pop("OPENRAL_ALLOW_NONCOMMERCIAL", None)
        try:
            rSkill._check_license(m, commercial_use=True)  # must not raise
            rSkill._check_license(m, commercial_use=False)
        finally:
            if env_backup is not None:
                os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"] = env_backup


# ── Registry (list / uninstall) ────────────────────────────────────────────────


class TestRegistry:
    def test_list_installed_empty_returns_empty(self, tmp_path: Path) -> None:
        """list_installed returns [] when registry does not exist."""
        reg = tmp_path / "rskills.json"
        assert rSkill.list_installed(registry_path=reg) == []

    def test_list_installed_returns_entries(self, tmp_path: Path) -> None:
        """list_installed returns entries written by _register."""
        reg = tmp_path / "rskills.json"
        e1 = _make_entry("test/rskill-a")
        e2 = _make_entry("test/rskill-b")
        e2 = e2.model_copy(update={"installed_at": "2026-06-01T00:00:00+00:00"})
        rSkill._register(e1, reg)
        rSkill._register(e2, reg)
        entries = rSkill.list_installed(registry_path=reg)
        assert len(entries) == 2
        repo_ids = {e.repo_id for e in entries}
        assert "test/rskill-a" in repo_ids
        assert "test/rskill-b" in repo_ids

    def test_register_replaces_existing_entry(self, tmp_path: Path) -> None:
        """Registering a skill twice updates the existing entry (no duplicates)."""
        reg = tmp_path / "rskills.json"
        e1 = _make_entry("test/rskill-a")
        e2 = e1.model_copy(update={"version": "0.3.0"})
        rSkill._register(e1, reg)
        rSkill._register(e2, reg)
        entries = rSkill.list_installed(registry_path=reg)
        assert len(entries) == 1
        assert entries[0].version == "0.3.0"

    def test_uninstall_removes_entry(self, tmp_path: Path) -> None:
        """uninstall returns True and removes the entry from the registry."""
        reg = tmp_path / "rskills.json"
        rSkill._register(_make_entry("test/rskill-a"), reg)
        removed = rSkill.uninstall("test/rskill-a", registry_path=reg)
        assert removed is True
        assert rSkill.list_installed(registry_path=reg) == []

    def test_uninstall_returns_false_when_not_found(self, tmp_path: Path) -> None:
        """uninstall returns False when repo_id is not in the registry."""
        reg = tmp_path / "rskills.json"
        rSkill._register(_make_entry("test/rskill-a"), reg)
        removed = rSkill.uninstall("test/rskill-b", registry_path=reg)
        assert removed is False
        assert len(rSkill.list_installed(registry_path=reg)) == 1

    def test_uninstall_no_registry_returns_false(self, tmp_path: Path) -> None:
        """uninstall returns False gracefully when registry file doesn't exist."""
        reg = tmp_path / "rskills.json"
        assert rSkill.uninstall("test/rskill-a", registry_path=reg) is False

    def test_list_sorted_newest_first(self, tmp_path: Path) -> None:
        """list_installed returns entries newest-first by installed_at."""
        reg = tmp_path / "rskills.json"
        old = _make_entry("test/old").model_copy(
            update={"installed_at": "2026-01-01T00:00:00+00:00"}
        )
        new = _make_entry("test/new").model_copy(
            update={"installed_at": "2026-06-01T00:00:00+00:00"}
        )
        rSkill._register(old, reg)
        rSkill._register(new, reg)
        entries = rSkill.list_installed(registry_path=reg)
        assert entries[0].repo_id == "test/new"

    def test_corrupt_registry_raises_ros_config_error(self, tmp_path: Path) -> None:
        """list_installed raises ROSConfigError when the JSON is invalid."""
        reg = tmp_path / "rskills.json"
        reg.write_text("NOT_VALID_JSON{{{", encoding="utf-8")
        with pytest.raises(ROSConfigError, match="Corrupt skill registry"):
            rSkill.list_installed(registry_path=reg)


# ── check_capabilities ─────────────────────────────────────────────────────────


class TestCheckCapabilities:
    def _manifest(
        self,
        embodiment_tags: list[str] | None = None,
        capabilities_required: dict[str, bool | float | int | str] | None = None,
    ) -> RSkillManifest:
        return RSkillManifest(
            name="test/skill",
            version="0.1.0",
            license=RSkillLicensePosture.APACHE_2_0,
            role="s1",
            kind="vla",
            model_family="smolvla",
            embodiment_tags=embodiment_tags or ["so100_follower"],
            capabilities_required=capabilities_required or {},
            weights_uri="hf://test/skill",
            chunk_size=16,
            latency_budget=RSkillLatencyBudget(per_chunk_ms=100.0),
            actuators_required=list(_DEFAULT_ACTUATORS),
            processors=_default_processors(),
            description="Loader-test rSkill fixture (capability checks).",
            actions=[RSkillAction.GENERALIST],
        )

    def test_tag_mismatch_raises(self) -> None:
        """Mismatched embodiment tags must raise ROSCapabilityMismatch."""
        m = self._manifest(embodiment_tags=["franka_panda"])
        caps = RobotCapabilities(embodiment_tags=["so100_follower"])
        with pytest.raises(ROSCapabilityMismatch, match="embodiment tag"):
            rSkill.check_capabilities(m, caps)

    def test_tag_match_passes(self) -> None:
        """Matching embodiment tags must not raise."""
        m = self._manifest(embodiment_tags=["so100_follower"])
        caps = RobotCapabilities(embodiment_tags=["so100_follower"])
        rSkill.check_capabilities(m, caps)  # no raise

    def test_perception_kind_exempt_from_embodiment_match(self) -> None:
        """Detector / vlm rSkills are embodiment-agnostic via the ``["any"]`` wildcard.

        Real in-tree perception manifests (CLAUDE.md §1.11) ship
        ``embodiment_tags: ["any"]`` and must clear the gate against any robot.
        """
        repo = Path(__file__).resolve().parents[2]
        caps = RobotCapabilities(embodiment_tags=["some_unrelated_robot"])
        for name in ("rtdetr-coco-r18", "qwen35-4b-nf4"):
            m = RSkillManifest.from_yaml(str(repo / "rskills" / name / "rskill.yaml"))
            assert m.kind in {"detector", "vlm"}
            assert m.embodiment_tags == ["any"]
            rSkill.check_embodiment_tags(m, caps)  # "any" wildcard — must not raise

    def test_bool_flag_fail_raises(self) -> None:
        """Required bool capability not met raises ROSCapabilityMismatch."""
        m = self._manifest(capabilities_required={"has_lidar": True})
        # V1 requires non-empty embodiment_tags; provide a matching robot tag
        # so the embodiment check passes and the capability check is what fires.
        caps = RobotCapabilities(embodiment_tags=["so100_follower"], has_lidar=False)
        with pytest.raises(ROSCapabilityMismatch, match="has_lidar"):
            rSkill.check_capabilities(m, caps)

    def test_bool_flag_satisfied_passes(self) -> None:
        """Required bool capability satisfied must not raise."""
        m = self._manifest(capabilities_required={"has_vision": True})
        caps = RobotCapabilities(embodiment_tags=["so100_follower"], has_vision=True)
        rSkill.check_capabilities(m, caps)

    def test_numeric_flag_below_threshold_raises(self) -> None:
        """Numeric capability below required threshold raises ROSCapabilityMismatch."""
        m = self._manifest(capabilities_required={"can_lift_kg": 5.0})
        caps = RobotCapabilities(embodiment_tags=["so100_follower"], can_lift_kg=2.0)
        with pytest.raises(ROSCapabilityMismatch, match="can_lift_kg"):
            rSkill.check_capabilities(m, caps)

    def test_numeric_flag_at_threshold_passes(self) -> None:
        """Numeric capability exactly at threshold must pass."""
        m = self._manifest(capabilities_required={"can_lift_kg": 5.0})
        caps = RobotCapabilities(embodiment_tags=["so100_follower"], can_lift_kg=5.0)
        rSkill.check_capabilities(m, caps)

    def test_unknown_flag_raises(self) -> None:
        """Requiring a flag that doesn't exist on RobotCapabilities raises."""
        m = self._manifest(capabilities_required={"has_telekinesis": True})
        caps = RobotCapabilities(embodiment_tags=["so100_follower"])
        with pytest.raises(ROSCapabilityMismatch, match="has_telekinesis"):
            rSkill.check_capabilities(m, caps)

    def test_empty_requirements_always_passes(self) -> None:
        """No capability requirements + matching embodiment tag must always pass."""
        m = self._manifest()
        rSkill.check_capabilities(m, RobotCapabilities(embodiment_tags=["so100_follower"]))

    # ── runtime + quantization ───────────────────────────────────────────────

    def _manifest_with_runtime(
        self,
        runtime: RSkillRuntime,
        quant_dtype: QuantizationDtype = QuantizationDtype.FP32,
    ) -> RSkillManifest:
        return RSkillManifest(
            name="test/rskill-runtime",
            version="0.1.0",
            license=RSkillLicensePosture.APACHE_2_0,
            role="s1",
            kind="vla",
            model_family="smolvla",
            embodiment_tags=["so100_follower"],
            weights_uri="hf://test/skill",
            runtime=runtime,
            quantization=QuantizationConfig(dtype=quant_dtype),
            chunk_size=16,
            latency_budget=RSkillLatencyBudget(per_chunk_ms=100.0),
            actuators_required=list(_DEFAULT_ACTUATORS),
            processors=_default_processors(),
            description="Loader-test rSkill fixture (runtime / quantization).",
            actions=[RSkillAction.GENERALIST],
        )

    @staticmethod
    def _caps_with_gpu_support(
        *,
        runtimes: list[RSkillRuntime] | None = None,
        dtypes: list[QuantizationDtype] | None = None,
    ) -> RobotCapabilities:
        caps = RobotCapabilities(embodiment_tags=["so100_follower"])
        object.__setattr__(caps, "gpu_supported_runtimes", list(runtimes or []))
        object.__setattr__(caps, "gpu_supported_dtypes", list(dtypes or []))
        return caps

    def test_runtime_unsupported_raises(self) -> None:
        """Skill requires TensorRT but the host only has PyTorch / ONNX."""
        m = self._manifest_with_runtime(RSkillRuntime.TENSORRT)
        caps = self._caps_with_gpu_support(runtimes=[RSkillRuntime.PYTORCH, RSkillRuntime.ONNX])
        with pytest.raises(ROSCapabilityMismatch, match="runtime"):
            rSkill.check_capabilities(m, caps)

    def test_runtime_supported_passes(self) -> None:
        m = self._manifest_with_runtime(RSkillRuntime.TENSORRT)
        caps = self._caps_with_gpu_support(runtimes=[RSkillRuntime.PYTORCH, RSkillRuntime.TENSORRT])
        rSkill.check_capabilities(m, caps)

    def test_runtime_unknown_skips_check(self) -> None:
        """Missing legacy runtime fields = unknown; should not enforce."""
        m = self._manifest_with_runtime(RSkillRuntime.TENSORRT)
        caps = RobotCapabilities(embodiment_tags=["so100_follower"])
        rSkill.check_capabilities(m, caps)  # no raise

    def test_quantization_dtype_unsupported_raises(self) -> None:
        """Skill needs FP4 but the host (Ada) only has up to FP8."""
        m = self._manifest_with_runtime(RSkillRuntime.TENSORRT, QuantizationDtype.FP4_NVFP4)
        caps = self._caps_with_gpu_support(
            runtimes=[RSkillRuntime.TENSORRT],
            dtypes=[
                QuantizationDtype.FP32,
                QuantizationDtype.FP16,
                QuantizationDtype.INT8,
            ],
        )
        with pytest.raises(ROSCapabilityMismatch, match="quantization"):
            rSkill.check_capabilities(m, caps)

    def test_quantization_dtype_supported_passes(self) -> None:
        """Skill needs FP4; Blackwell host supports it."""
        m = self._manifest_with_runtime(RSkillRuntime.TENSORRT, QuantizationDtype.FP4_NVFP4)
        caps = self._caps_with_gpu_support(
            runtimes=[RSkillRuntime.TENSORRT], dtypes=[QuantizationDtype.FP4_NVFP4]
        )
        rSkill.check_capabilities(m, caps)

    def test_quantization_dtype_unknown_skips_check(self) -> None:
        m = self._manifest_with_runtime(RSkillRuntime.TENSORRT, QuantizationDtype.FP4_NVFP4)
        # runtime declared, dtype unknown: only the runtime check applies.
        caps = self._caps_with_gpu_support(runtimes=[RSkillRuntime.TENSORRT])
        rSkill.check_capabilities(m, caps)


# ── check_sensors ──────────────────────────────────────────────────────────────


def _camera(
    name: str,
    *,
    vla_feature_key: str | None = None,
    width: int = 256,
    height: int = 256,
    modality: SensorModality = SensorModality.RGB,
) -> SensorSpec:
    return SensorSpec(
        name=name,
        modality=modality,
        frame_id="world",
        rate_hz=20.0,
        vla_feature_key=vla_feature_key,
        intrinsics=IntrinsicsPinhole(
            width=width,
            height=height,
            fx=float(width) * 0.75,
            fy=float(height) * 0.75,
            cx=float(width) / 2.0,
            cy=float(height) / 2.0,
        ),
    )


def _manifest_with_sensors(reqs: list[SensorRequirement]) -> RSkillManifest:
    return RSkillManifest(
        name="test/skill",
        version="0.1.0",
        license=RSkillLicensePosture.APACHE_2_0,
        role="s1",
        kind="vla",
        model_family="smolvla",
        embodiment_tags=["so100_follower"],
        sensors_required=reqs,
        weights_uri="hf://test/skill",
        chunk_size=16,
        latency_budget=RSkillLatencyBudget(per_chunk_ms=100.0),
        actuators_required=list(_DEFAULT_ACTUATORS),
        processors=_default_processors(),
        description="Loader-test rSkill fixture (sensor checks).",
        actions=[RSkillAction.GENERALIST],
    )


class TestCheckSensors:
    def test_no_requirements_always_passes(self) -> None:
        rSkill.check_sensors(_manifest_with_sensors([]), [])
        rSkill.check_sensors(_manifest_with_sensors([]), [_camera("cam")])

    def test_keyed_match_passes(self) -> None:
        m = _manifest_with_sensors(
            [
                SensorRequirement(
                    modality=SensorModality.RGB,
                    vla_feature_key="observation.images.camera1",
                    min_width=224,
                    min_height=224,
                )
            ]
        )
        sensors = [_camera("cam", vla_feature_key="observation.images.camera1")]
        rSkill.check_sensors(m, sensors)  # no raise

    def test_keyed_missing_raises(self) -> None:
        m = _manifest_with_sensors(
            [
                SensorRequirement(
                    modality=SensorModality.RGB,
                    vla_feature_key="observation.images.camera1",
                )
            ]
        )
        with pytest.raises(ROSCapabilityMismatch, match="vla_feature_key"):
            rSkill.check_sensors(m, [_camera("other", vla_feature_key="other.key")])

    def test_keyed_modality_mismatch_raises(self) -> None:
        m = _manifest_with_sensors(
            [
                SensorRequirement(
                    modality=SensorModality.RGB,
                    vla_feature_key="observation.images.camera1",
                )
            ]
        )
        sensors = [
            _camera(
                "depth_cam",
                vla_feature_key="observation.images.camera1",
                modality=SensorModality.DEPTH,
            )
        ]
        with pytest.raises(ROSCapabilityMismatch, match="modality"):
            rSkill.check_sensors(m, sensors)

    def test_keyed_resolution_too_low_raises(self) -> None:
        m = _manifest_with_sensors(
            [
                SensorRequirement(
                    modality=SensorModality.RGB,
                    vla_feature_key="observation.images.camera1",
                    min_width=224,
                    min_height=224,
                )
            ]
        )
        sensors = [
            _camera("cam", vla_feature_key="observation.images.camera1", width=128, height=128)
        ]
        with pytest.raises(ROSCapabilityMismatch, match="width"):
            rSkill.check_sensors(m, sensors)

    def test_modality_count_satisfied(self) -> None:
        m = _manifest_with_sensors([SensorRequirement(modality=SensorModality.RGB, count=2)])
        sensors = [_camera("cam1"), _camera("cam2")]
        rSkill.check_sensors(m, sensors)  # no raise

    def test_modality_count_unsatisfied_raises(self) -> None:
        m = _manifest_with_sensors([SensorRequirement(modality=SensorModality.RGB, count=2)])
        with pytest.raises(ROSCapabilityMismatch, match="modality"):
            rSkill.check_sensors(m, [_camera("only_one")])

    def test_modality_count_resolution_filtered_out(self) -> None:
        m = _manifest_with_sensors(
            [SensorRequirement(modality=SensorModality.RGB, count=2, min_width=224, min_height=224)]
        )
        sensors = [_camera("hi", width=256, height=256), _camera("lo", width=64, height=64)]
        with pytest.raises(ROSCapabilityMismatch, match="modality"):
            rSkill.check_sensors(m, sensors)


# ── check_compatibility (umbrella) ────────────────────────────────────────────


class TestCheckCompatibility:
    def _robot(self, *, embodiment_tags: list[str], sensors: list[SensorSpec]) -> RobotDescription:
        return RobotDescription(
            name="test_robot",
            embodiment_kind=EmbodimentKind.MANIPULATOR,
            joints=[
                JointSpec(
                    name="j",
                    joint_type=JointType.REVOLUTE,
                    parent_link="base",
                    child_link="link_1",
                )
            ],
            sensors=sensors,
            capabilities=RobotCapabilities(embodiment_tags=embodiment_tags),
            safety=SafetyEnvelope(),
        )

    def test_passes_when_both_tags_and_sensors_match(self) -> None:
        m = _manifest_with_sensors(
            [
                SensorRequirement(
                    modality=SensorModality.RGB,
                    vla_feature_key="observation.images.camera1",
                )
            ]
        )
        robot = self._robot(
            embodiment_tags=["so100_follower"],
            sensors=[_camera("cam", vla_feature_key="observation.images.camera1")],
        )
        rSkill.check_compatibility(m, robot)  # no raise

    def test_tag_mismatch_short_circuits_before_sensor_check(self) -> None:
        m = _manifest_with_sensors([])  # empty sensor reqs
        m = m.model_copy(update={"embodiment_tags": ["franka_panda"]})
        robot = self._robot(embodiment_tags=["so100_follower"], sensors=[])
        with pytest.raises(ROSCapabilityMismatch, match="embodiment tag"):
            rSkill.check_compatibility(m, robot)

    def test_sensor_mismatch_raises_when_tags_match(self) -> None:
        m = _manifest_with_sensors(
            [
                SensorRequirement(
                    modality=SensorModality.RGB,
                    vla_feature_key="observation.images.camera1",
                )
            ]
        )
        robot = self._robot(
            embodiment_tags=["so100_follower"],
            sensors=[],  # no cameras
        )
        with pytest.raises(ROSCapabilityMismatch, match="vla_feature_key"):
            rSkill.check_compatibility(m, robot)

    def test_rldx1_simpler_widowx_declares_its_real_non_square_resolution(self) -> None:
        """The RLDX-1 SIMPLER-WidowX rSkill must declare its true 320x256 input.

        The sidecar resizes every frame to ``_SIMPLER_WIDOWX_IMAGE_HW = (256, 320)``
        (H, W) before the SIMPLER WidowX wire obs (see
        ``python/sim/src/openral_sim/policies/rldx.py``, ``_build_simpler_widowx_obs``
        / ``_resize_to_hw``). A square 256x256 floor under-declared width by 64px.
        """
        repo = Path(__file__).resolve().parents[2]
        m = RSkillManifest.from_yaml(
            str(repo / "rskills" / "rldx1-ft-simpler-widowx-nf4" / "rskill.yaml")
        )
        robot = RobotDescription.from_yaml(str(repo / "robots" / "widowx" / "robot.yaml"))

        (req,) = m.sensors_required
        assert (req.min_width, req.min_height) == (320, 256)

        # The skill runs in the simpler_env scene, which declares the gripper encoding it
        # consumes (SCENES gripper_convention); sim_runner passes it the same way. The bare
        # widowx end effector is the MuJoCo twin's normalized_open_unit (#740).
        rSkill.check_compatibility(
            m, robot, scene_gripper_convention="normalized_open_symmetric"
        )  # must not raise


# ── InstalledRSkillEntry schema round-trip ──────────────────────────────────────


class TestInstalledSkillEntry:
    def test_json_round_trip(self) -> None:
        """InstalledRSkillEntry must serialise to JSON and deserialise back cleanly."""
        entry = _make_entry()
        serialised = json.dumps(entry.model_dump())
        restored = InstalledRSkillEntry.model_validate_json(serialised)
        assert restored == entry

    def test_defaults_are_sensible(self) -> None:
        """Required fields only; defaults must be safe."""
        e = InstalledRSkillEntry(
            repo_id="x/y",
            local_dir="/tmp/xy",
            manifest_path="/tmp/xy/rskill.yaml",
            installed_at="2026-01-01T00:00:00+00:00",
        )
        assert e.version == "0.1.0"
        assert e.role == "s1"
        assert e.embodiment_tags == []
        assert e.revision is None


# ── rSkill.__repr__ ────────────────────────────────────────────────────────────


class TestRepr:
    def test_repr_contains_name_version_license(self, tmp_path: Path) -> None:
        """__repr__ must include name, version, and license posture."""
        p = _write_yaml(tmp_path, _APACHE_YAML)
        pkg = rSkill.from_yaml(p)
        r = repr(pkg)
        assert "test/rskill-alpha" in r
        assert "0.2.0" in r
        assert "apache-2.0" in r


# ── validate_skill_ref ───────────────────────────────────────────────────────


class TestValidateSkillRef:
    """Exercises bare rSkill reference validation."""

    def test_bare_local_name_passes_through(self) -> None:
        assert validate_skill_ref("smolvla-libero") == "smolvla-libero"

    def test_bare_path_passes_through(self) -> None:
        assert validate_skill_ref("rskills/smolvla-libero") == "rskills/smolvla-libero"

    def test_hf_repo_id_passes_through(self) -> None:
        ref = "OpenRAL/rskill-smolvla-franka_panda-libero_spatial"
        assert validate_skill_ref(ref) == ref

    def test_surrounding_whitespace_is_stripped(self) -> None:
        assert validate_skill_ref("  smolvla-libero  ") == "smolvla-libero"

    def test_empty_string_rejected(self) -> None:
        with pytest.raises(ROSConfigError):
            validate_skill_ref("")

    def test_whitespace_only_rejected(self) -> None:
        with pytest.raises(ROSConfigError):
            validate_skill_ref("   ")

    @pytest.mark.parametrize(
        "bad",
        [
            "hf://openral/smolvla-libero",
            "local:///tmp/skill",
            "file:///tmp/skill",
            "http://example.com/skill",
            "https://example.com/skill",
        ],
    )
    def test_explicit_schemes_rejected(self, bad: str) -> None:
        """Explicit URI schemes are rejected — only bare refs are accepted."""
        with pytest.raises(ROSConfigError):
            validate_skill_ref(bad)


# ── snapshot directories resolve to themselves ──────────────────────────────


def test_snapshot_dir_with_weights_resolves_to_itself(tmp_path: Path) -> None:
    """A directory holding ``rskill.yaml`` + ``model.safetensors`` is the weights.

    This is what ``rSkill.from_pretrained`` leaves in ``~/.cache/openral/rskills``.
    Following its manifest's ``hf://`` pointer from there re-resolves a repo that
    was just downloaded through the *default* HF cache — a second fetch online, a
    hard failure offline (observed on the OpenArm cell, 2026-09-22).
    """
    from openral_rskill.loader import resolve_rskill_to_hf, resolve_rskill_to_hf_with_revision

    manifest_src = Path(__file__).resolve().parents[2] / "rskills" / "act-libero" / "rskill.yaml"
    snapshot = tmp_path / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "rskill.yaml").write_text(manifest_src.read_text(encoding="utf-8"))

    # Without weights next to it, an rSkill directory still follows weights_uri
    # (this is every in-tree ``rskills/<name>/``).
    repo_id, revision = resolve_rskill_to_hf_with_revision(str(snapshot))
    assert not repo_id.startswith("/"), repo_id
    assert revision is not None and len(revision) == 40  # the manifest's @<sha> pin

    (snapshot / "model.safetensors").write_bytes(b"")
    repo_id, revision = resolve_rskill_to_hf_with_revision(str(snapshot))
    assert repo_id == str(snapshot.resolve())
    assert revision is None
    assert resolve_rskill_to_hf(str(snapshot)) == str(snapshot.resolve())


def test_sharded_snapshot_dir_resolves_to_itself(tmp_path: Path) -> None:
    """A sharded checkpoint (index + shards, as ``save_pretrained`` writes) is weights too.

    Without this it fell through to the manifest's ``hf://`` pointer: a second
    download online, a hard failure under ``HF_HUB_OFFLINE=1``.
    """
    import json

    from openral_rskill.loader import resolve_rskill_to_hf_with_revision

    manifest_src = Path(__file__).resolve().parents[2] / "rskills" / "act-libero" / "rskill.yaml"
    snapshot = tmp_path / "snapshots" / "sharded"
    snapshot.mkdir(parents=True)
    (snapshot / "rskill.yaml").write_text(manifest_src.read_text(encoding="utf-8"))
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    for shard in shards:
        (snapshot / shard).write_bytes(b"")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {"a.weight": shards[0], "b.weight": shards[1]}})
    )
    repo_id, revision = resolve_rskill_to_hf_with_revision(str(snapshot))
    assert repo_id == str(snapshot.resolve())
    assert revision is None


def test_resolve_rskill_snapshot_with_a_torch_checkpoint_resolves_to_itself(tmp_path: Path) -> None:
    """A snapshot bundling a ``.pt`` (Cosmos Policy style) is used in place, not re-fetched."""
    from openral_rskill.loader import resolve_rskill_to_hf_with_revision

    manifest_src = Path(__file__).resolve().parents[2] / "rskills" / "act-libero" / "rskill.yaml"
    snapshot = tmp_path / "snapshots" / "torch"
    snapshot.mkdir(parents=True)
    (snapshot / "rskill.yaml").write_text(manifest_src.read_text(encoding="utf-8"))
    (snapshot / "policy.pt").write_bytes(b"")
    assert resolve_rskill_to_hf_with_revision(str(snapshot)) == (str(snapshot.resolve()), None)


# ── missing_resource_cause: what retires a skill ──────────────────────────────


def _rewrapped(cause: BaseException) -> FileNotFoundError:
    """lerobot's rewrap of any download error (``processor/pipeline.py`` catches all)."""
    exc = FileNotFoundError("policy_preprocessor.json not found on the HuggingFace Hub")
    exc.__cause__ = cause
    return exc


@pytest.mark.parametrize(
    ("cause", "missing"),
    [
        (TimeoutError("read timed out"), False),
        (OSError(28, "No space left on device"), False),
        (json.JSONDecodeError("Expecting value", "", 0), False),
        (FileNotFoundError(2, "No such file", "/opt/w/model.safetensors"), True),
    ],
)
def test_a_rewrapped_error_is_classified_by_its_cause(cause: BaseException, missing: bool) -> None:
    """Only a cause proving something is missing counts; a blip under lerobot's rewrap does not."""
    from openral_rskill.loader import missing_resource_cause

    assert (missing_resource_cause(_rewrapped(cause)) is not None) is missing


@pytest.mark.parametrize(
    ("name", "missing"),
    [
        ("repo_not_found", True),
        ("revision_not_found", True),
        ("entry_not_found", True),
        ("gated", True),
        ("token_rejected", True),
        ("unavailable", False),
    ],
)
def test_recorded_hub_replies(name: str, missing: bool) -> None:
    """Recorded Hub replies, through huggingface_hub's own status mapping."""
    pytest.importorskip("httpx", reason="the recorded Hub replies are httpx responses")
    from openral_rskill.loader import hub_download_error, missing_resource_cause

    from tests.unit.fakes.fake_hf_hub_responses import hub_error

    exc = _rewrapped(hub_error(name))
    assert (missing_resource_cause(exc) is not None) is missing
    err = hub_download_error(exc, "OpenRAL/x", "snapshot")
    assert isinstance(err, ROSConfigError if missing else ROSRuntimeError)


def test_an_error_raised_while_handling_a_404_is_itself() -> None:
    """Only ``__cause__`` is read: an OOM in a fallback load is not 'missing'."""
    from openral_rskill.loader import missing_resource_cause

    try:
        raise FileNotFoundError("model.safetensors")
    except FileNotFoundError:
        try:
            raise RuntimeError("CUDA out of memory") from None
        except RuntimeError as oom:
            assert missing_resource_cause(oom) is None


def test_a_cyclic_cause_chain_ends() -> None:
    """A cycle (``a`` caused by ``b`` caused by ``a``) ends the walk instead of hanging."""
    from openral_rskill.loader import missing_resource_cause

    a, b = FileNotFoundError("a"), FileNotFoundError("b")
    a.__cause__, b.__cause__ = b, a
    assert missing_resource_cause(a) is None


def test_offline_and_uncached_is_missing_only_in_offline_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uncached while online may be a network blip; under ``HF_HUB_OFFLINE=1`` it never arrives."""
    from huggingface_hub import constants
    from huggingface_hub.errors import LocalEntryNotFoundError
    from openral_rskill.loader import missing_resource_cause

    exc = LocalEntryNotFoundError("not cached")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    assert missing_resource_cause(exc) is None
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert missing_resource_cause(exc) is exc


@pytest.mark.parametrize(
    ("reply", "kind", "match"),
    [
        # Missing for good: the skill retires (ROSConfigError).
        ("repo_not_found", ROSConfigError, "missing on the Hub: RepositoryNotFoundError"),
        ("revision_not_found", ROSConfigError, "missing on the Hub: RevisionNotFoundError"),
        ("entry_not_found", ROSConfigError, r"missing on the Hub: \w*EntryNotFoundError"),
        ("gated", ROSConfigError, "gated"),
        # An outage may clear by itself: the skill stays available (ROSRuntimeError).
        ("unavailable", ROSRuntimeError, r"Failed to download rskill\.yaml"),
    ],
)
def test_load_rskill_manifest_types_a_recorded_hub_reply(
    tmp_path: Path, reply: str, kind: type[Exception], match: str
) -> None:
    """``load_rskill_manifest`` types a Hub failure as ``from_pretrained`` does (#829)."""
    from openral_rskill.loader import load_rskill_manifest

    from tests.unit.fakes.fake_hf_hub_responses import hub_error

    hub = _FakeHub(tmp_path / "unused.yaml", tmp_path, download_error=hub_error(reply))
    with _patch_hub(hub), pytest.raises(kind, match=match):
        load_rskill_manifest(f"OpenRAL/zz-unpublished-{reply}")


def test_load_rskill_manifest_calls_a_hub_timeout_an_outage(tmp_path: Path) -> None:
    """A read that timed out is a ``ROSRuntimeError``, never a broken skill."""
    import httpx
    from openral_rskill.loader import load_rskill_manifest

    timeout = httpx.ReadTimeout("read timed out")
    hub = _FakeHub(tmp_path / "unused.yaml", tmp_path, download_error=timeout)
    with _patch_hub(hub), pytest.raises(ROSRuntimeError, match="read timed out"):
        load_rskill_manifest("OpenRAL/zz-unpublished-timeout")


def test_load_rskill_manifest_calls_a_missing_path_a_config_error(tmp_path: Path) -> None:
    """A path that does not exist is not a Hub repo id either: ``ROSConfigError``, no fetch."""
    from openral_rskill.loader import load_rskill_manifest

    with pytest.raises(ROSConfigError, match="not a Hub repo id"):
        load_rskill_manifest(str(tmp_path / "no" / "such" / "rskill"))


def test_load_rskill_manifest_does_not_call_a_hub_value_error_a_bad_reference(
    tmp_path: Path,
) -> None:
    """A Hub error that is also a ``ValueError`` (a 400 here; an unreachable Hub's
    ``LocalEntryNotFoundError`` before huggingface_hub 1.0) is not "not a Hub repo id"."""
    import httpx
    from huggingface_hub.errors import BadRequestError
    from openral_rskill.loader import load_rskill_manifest

    url = "https://huggingface.co/OpenRAL/zz-unpublished-400/resolve/main/rskill.yaml"
    bad = BadRequestError(
        "Bad request", response=httpx.Response(400, request=httpx.Request("HEAD", url))
    )
    assert isinstance(bad, ValueError)
    hub = _FakeHub(tmp_path / "unused.yaml", tmp_path, download_error=bad)
    with _patch_hub(hub), pytest.raises(ROSRuntimeError, match=r"Failed to download rskill\.yaml"):
        load_rskill_manifest("OpenRAL/zz-unpublished-400")


def test_a_hub_client_without_disabled_repo_error_still_types_a_missing_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """huggingface_hub 0.20 (allowed by the pin) has no ``DisabledRepoError``: a missing
    ``rskill.yaml`` is still missing for good, not an outage."""
    from huggingface_hub import errors
    from openral_rskill.loader import missing_resource_cause

    from tests.unit.fakes.fake_hf_hub_responses import hub_error

    missing = hub_error("entry_not_found")
    monkeypatch.delattr(errors, "DisabledRepoError")
    assert missing_resource_cause(missing) is missing
