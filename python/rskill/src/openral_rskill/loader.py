"""rSkill loader — HF Hub download, manifest validation, license guard, local registry.

This module provides ``rSkill``: the packaged, capability-tagged
distribution format for a robot skill (CLAUDE.md §3 rSkill packaging / RFC §1.4, §8.7).

.. warning::
   Cryptographic signature verification of skills (sigstore) is **not yet
   implemented**.  ``from_pretrained`` / ``from_yaml`` validate
   the manifest schema and license posture but do **not** verify provenance of
   the downloaded weights.  Set ``OPENRAL_REQUIRE_SIGNED_SKILLS=1`` to fail
   closed (refuse to load) until verification lands.

Separation of concerns
-----------------------
- ``rSkill``      — on-disk / Hub-side *package* (manifest + weights + engines).
- ``Skill``       — in-process lifecycle *node* (ABC in ``openral_rskill.base``).
- ``RSkillInfo``   — runtime state snapshot of a live ``Skill``.
- ``RSkillManifest`` — Pydantic schema (in ``openral_core.schemas``).

Usage
-----
::

    # Install from HF Hub (downloads manifest + weights, registers locally):
    skill_pkg = rSkill.from_pretrained("openral/rskill-pick-cube-so100")

    # Load from a local rskill.yaml without network access:
    skill_pkg = rSkill.from_yaml("/path/to/rskill.yaml")

    # List all installed rSkills:
    entries = rSkill.list_installed()

    # Remove from registry (does NOT delete cached weights):
    rSkill.uninstall("openral/rskill-pick-cube-so100")
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog
import yaml
from openral_core.exceptions import (
    ROSCapabilityMismatch,
    ROSConfigError,
    ROSError,
    ROSRuntimeError,
)
from openral_core.licensing import (
    ALLOW_NONCOMMERCIAL_ENV,
    commercial_deployment_from_env,
    license_blocks_loading,
)
from openral_core.schemas import (
    EXECUTE_RSKILL_KINDS,
    ComputeSpec,
    ControlMode,
    RobotCapabilities,
    RobotDescription,
    RSkillEvalResult,
    RSkillLicensePosture,
    RSkillManifest,
    SensorRequirement,
    SensorSpec,
    canonical_slots_for_representation,
)
from pydantic import BaseModel, Field, ValidationError

log = structlog.get_logger(__name__)

# ── Registry / cache paths ─────────────────────────────────────────────────────

_DATA_HOME = Path(os.environ.get("OPENRAL_DATA_HOME", Path.home() / ".local" / "share" / "openral"))
_CACHE_HOME = Path(
    os.environ.get("OPENRAL_CACHE_HOME", Path.home() / ".cache" / "openral" / "rskills")
)

DEFAULT_REGISTRY_PATH: Path = _DATA_HOME / "rskills.json"
"""Default JSON registry file written by ``rSkill.from_pretrained``."""

# In-process LRU for resolved rSkill manifests (avoids re-fetching the same
# rskill.yaml from the HF Hub every time a config references it).
_RSKILL_MANIFEST_CACHE: dict[str, RSkillManifest] = {}

# Fail-closed switch for operators who require verified provenance.  Skill
# signature verification (sigstore) is not yet implemented; when this
# is set to "1", the loader refuses to load any skill rather than silently
# trusting unverified weights.  CLAUDE.md §1.1 (safety beats helpfulness).
_REQUIRE_SIGNED_ENV = "OPENRAL_REQUIRE_SIGNED_SKILLS"

# The explicit embodiment-agnostic wildcard. An rSkill that runs on
# every embodiment — perception kinds (detector / vlm / reward) and ``playbook``
# decision procedures — declares ``embodiment_tags: ["any"]``; the rSkill↔robot
# embodiment gate treats this as match-any. Agnosticism is *declared*, never
# derived from an empty tag list (which the manifest validator now rejects).
_EMBODIMENT_ANY_TAG: str = "any"

# A HF Hub commit id: the directory name ``hf_hub_download`` caches a file under
# (``.../snapshots/<sha>/rskill.yaml``). ``install_snapshot`` pins the snapshot to it.
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


# Per posture: the log event when it loads, what the refusal calls the weights, the log note.
_NON_COMMERCIAL_TEXT = (
    "rskill.non_commercial_override",
    "non-commercial weights",
    "Non-commercial weights loaded; ensure research-only deployment.",
)
#: Postures that allow, or may allow, commercial use on terms the operator has to accept.
_RESTRICTED_LICENSE_TEXT = {
    RSkillLicensePosture.LLAMA_2: (
        "rskill.llama2_license",
        "weights under the Llama 2 Community License (Acceptable Use Policy; a Meta license "
        "above 700 million monthly users)",
        "Llama 2 Community License. Comply with its Acceptable Use Policy and notice rules.",
    ),
    RSkillLicensePosture.PROPRIETARY: (
        "rskill.proprietary_license",
        "weights under a vendor's own terms",
        "Vendor terms (e.g. SAM 3, Helix), often with banned uses. Review and comply with them.",
    ),
    RSkillLicensePosture.UNKNOWN: (
        "rskill.unknown_license",
        "weights with no known license",
        "No license is declared for these weights. Verify before deployment.",
    ),
}


def _install_is_commercial(manifest: RSkillManifest, *, commercial_use: bool) -> bool:
    """Whether an install or a local open of ``manifest`` is judged as commercial.

    Non-commercial weights ask for the acknowledgement at install time on every host.
    Vendor-terms and undeclared licenses are refused only where the operator declared a
    commercial deployment; elsewhere they install with a warning.
    """
    if manifest.license in _RESTRICTED_LICENSE_TEXT:
        return commercial_use and commercial_deployment_from_env()
    return commercial_use


def check_deployment_license(manifest: RSkillManifest) -> None:
    """Refuse weights not cleared for commercial use in a commercial deployment (§1.9).

    For the backends that load a manifest without ``rSkill.from_pretrained`` /
    ``from_yaml`` (detectors, segmenters, the scene VLM, reward monitors).

    Raises:
        ROSConfigError: ``OPENRAL_COMMERCIAL_DEPLOYMENT`` is set, the license is
            non-commercial, Llama 2, proprietary or unknown, and
            ``OPENRAL_ALLOW_NONCOMMERCIAL=1`` is not set.
    """
    rSkill._check_license(manifest, commercial_use=commercial_deployment_from_env())


def parse_rskill_manifest(path: str | Path, *, source: str | None = None) -> RSkillManifest:
    """Parse and validate the ``rskill.yaml`` at ``path``; any failure is a ``ROSConfigError``.

    The loader's one uncached manifest parse (``fetch_manifest``, ``from_yaml``,
    ``load_rskill_manifest``, the runner's ``ManifestSkillResolver``). CLAUDE.md §5
    makes a bad manifest or invalid YAML a ``ROSConfigError``; its message names
    every failing field (``loc: msg``). The refusal is logged at DEBUG as
    ``rskill.manifest_refused`` because CLI commands print JSON on stdout, where
    structlog's stock renderer also writes; the raised error is what callers
    surface.

    Args:
        path: Filesystem path to the manifest.
        source: How the caller referred to it (repo id, name or path), for the
            message; defaults to ``path``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ROSConfigError: If the YAML is malformed or fails schema validation.

    Example:
        >>> parse_rskill_manifest("rskills/smolvla-libero/rskill.yaml").kind
        'vla'
    """
    label = source or str(path)
    try:
        return RSkillManifest.from_yaml(str(path))
    except ValidationError as exc:
        errors = [
            f"{'.'.join(str(part) for part in e['loc']) or 'manifest'}: {e['msg']}"
            for e in exc.errors()
        ]
    except yaml.YAMLError as exc:
        errors = [f"invalid YAML: {exc}"]
    log.debug("rskill.manifest_refused", source=label, path=str(path), errors=errors)
    raise ROSConfigError(f"rSkill manifest {label!r} is invalid: {'; '.join(errors)}")


# ── Registry entry schema ──────────────────────────────────────────────────────


class InstalledRSkillEntry(BaseModel):
    """One row in the local rSkill registry (``~/.local/share/openral/rskills.json``).

    Attributes:
        repo_id: HF Hub repository identifier, e.g. ``"openral/rskill-pick-cube-so100"``.
        version: SemVer version string from the manifest.
        revision: HF Hub commit SHA (None when installed from a local path).
        local_dir: Absolute path to the snapshot directory in the HF Hub cache.
        manifest_path: Absolute path to the ``rskill.yaml`` file on disk.
        license: License posture value string from ``RSkillLicensePosture``.
        role: Skill slot, ``"s1"`` or ``"s2"`` (derived from the manifest's ``kind``).
        embodiment_tags: Embodiment tags declared in the manifest.
        installed_at: ISO 8601 timestamp of installation.

    Example:
        >>> entry = InstalledRSkillEntry(
        ...     repo_id="example/skill",
        ...     version="0.1.0",
        ...     revision=None,
        ...     local_dir="/tmp/skills/example",
        ...     manifest_path="/tmp/skills/example/rskill.yaml",
        ...     license="apache-2.0",
        ...     role="s1",
        ...     embodiment_tags=["so100_follower"],
        ...     installed_at="2026-01-01T00:00:00+00:00",
        ... )
        >>> entry.repo_id
        'example/skill'
    """

    repo_id: str
    version: str = "0.1.0"
    revision: str | None = None
    local_dir: str
    manifest_path: str
    license: str = RSkillLicensePosture.UNKNOWN.value
    role: str = "s1"
    embodiment_tags: list[str] = Field(default_factory=list)
    installed_at: str


# ── rSkill ─────────────────────────────────────────────────────────────────────


class rSkill:  # noqa: N801  # reason: rSkill is the official package-format name (CLAUDE.md §3)
    """Packaged, capability-tagged robot skill from the HF Hub.

    .. warning::
       Signature verification (sigstore) is not yet implemented; the
       loader validates the manifest and license but does not verify the
       provenance of downloaded weights.  See module docstring.

    An ``rSkill`` represents the *distribution artefact*: the ``rskill.yaml``
    manifest plus the associated weight files stored in the HF Hub cache (or
    locally).  It is distinct from the runtime ``Skill``
    ABC, which is the in-process lifecycle node.

    Typical workflow::

        pkg = rSkill.from_pretrained("openral/rskill-pick-cube-so100")
        # pkg.manifest  → RSkillManifest (license, embodiment_tags, latency_budget …)
        # pkg.local_dir → Path to weights on disk

    Attributes:
        manifest: Parsed and validated ``RSkillManifest``.
        local_dir: Filesystem path to the directory containing all skill files.
    """

    def __init__(self, manifest: RSkillManifest, local_dir: Path) -> None:
        """Store the manifest and local directory path.

        Args:
            manifest: Parsed and validated rSkill manifest.
            local_dir: Filesystem path to the directory containing all skill files.
        """
        self.manifest = manifest
        self.local_dir = local_dir

    # ── Constructors ───────────────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        *,
        revision: str | None = None,
        cache_dir: Path | None = None,
        force_download: bool = False,
        commercial_use: bool = True,
        registry_path: Path | None = None,
    ) -> rSkill:
        """Download an rSkill from the HF Hub, validate it, and register it locally.

        Steps performed in order:

        1. ``fetch_manifest``: download ``rskill.yaml`` and validate it.
        2. Run the license guard (hard-block for NVIDIA non-commercial without env).
        3. ``install_snapshot``: the provenance guard (warn that signatures are
           unverified; fail closed if ``OPENRAL_REQUIRE_SIGNED_SKILLS=1``), the
           full snapshot pinned to the commit the manifest came from, and the
           local JSON registry entry.

        .. warning::
           No cryptographic signature verification is performed.  The
           weights are trusted on the basis of HF Hub transport security only.
           Pin ``revision`` to a commit SHA for reproducibility, and treat any
           ``*.pt`` weights as untrusted code (see ``PyTorchRuntime``).

        Args:
            repo_id: HF Hub repository, e.g. ``"openral/rskill-pick-cube-so100"``.
            revision: Git commit SHA or branch to pin.  ``None`` uses the latest
                commit on the default branch (not reproducible — pin in production).
            cache_dir: Override the default HF Hub cache directory.
            force_download: Re-download even if cached files exist.
            commercial_use: Set to ``False`` if the calling deployment is
                non-commercial research.  Relaxes the NVIDIA non-commercial guard.
            registry_path: Override the default registry JSON path.

        Returns:
            A validated ``rSkill`` instance ready for use.

        Raises:
            ROSConfigError: If the manifest is invalid or missing, the license blocks
                the deployment, or ``huggingface_hub`` is not installed.
            ROSRuntimeError: A download failed in a way that may clear by itself.
            ImportError: Propagated if ``huggingface_hub`` is not importable (caught
                and re-raised as ``ROSConfigError``).

        Example:
            >>> # rSkill.from_pretrained("openral/rskill-pick-cube-so100")
            >>> # rSkill.from_pretrained("openral/rskill-pick-cube-so100", revision="abc123")
        """
        manifest, manifest_path = cls.fetch_manifest(
            repo_id, revision=revision, cache_dir=cache_dir, force_download=force_download
        )
        cls._check_license(
            manifest, commercial_use=_install_is_commercial(manifest, commercial_use=commercial_use)
        )
        return cls.install_snapshot(
            repo_id,
            manifest,
            manifest_path,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            registry_path=registry_path,
        )

    @classmethod
    def install_snapshot(
        cls,
        repo_id: str,
        manifest: RSkillManifest,
        manifest_path: Path,
        *,
        revision: str | None = None,
        cache_dir: Path | None = None,
        force_download: bool = False,
        registry_path: Path | None = None,
    ) -> rSkill:
        """Download the weights for a manifest already fetched (and license-checked).

        The second half of ``from_pretrained``, for a caller that gated the
        manifest itself (the ROS runner's ``ManifestSkillResolver``): warns on
        unknown benchmarks, runs the provenance guard, downloads the snapshot and
        registers it. The snapshot is pinned to the commit ``manifest_path`` was
        fetched at (``fetch_manifest`` returns ``.../snapshots/<sha>/rskill.yaml``),
        so a branch that moves between the two downloads cannot swap in weights or
        a manifest that were never checked. When the Hub does not answer, a cached
        snapshot is registered only if its cached file list shows that it is whole.

        Args:
            repo_id: HF Hub repository the manifest came from.
            manifest: The manifest ``fetch_manifest`` returned.
            manifest_path: The path ``fetch_manifest`` returned.
            revision: The revision the caller asked for, recorded in the registry.
            cache_dir: Override the default HF Hub cache directory.
            force_download: Re-download even if cached files exist.
            registry_path: Override the default registry JSON path.

        Returns:
            The installed ``rSkill``.

        Raises:
            ROSConfigError: ``huggingface_hub`` is missing, the snapshot is missing
                for good (``hub_download_error``), or ``OPENRAL_REQUIRE_SIGNED_SKILLS=1``
                (provenance).
            ROSRuntimeError: The download failed in a way that may clear by itself
                (Hub 5xx, timeout, offline-uncached while online).

        Example:
            >>> # manifest, path = rSkill.fetch_manifest("openral/rskill-pick-cube-so100")
            >>> # rSkill.install_snapshot("openral/rskill-pick-cube-so100", manifest, path)
        """
        try:
            import huggingface_hub  # noqa: F401, PLC0415  # reason: presence probe
        except ImportError as exc:
            raise ROSConfigError(
                "rSkill.install_snapshot requires 'huggingface_hub'. "
                "Install it: uv add huggingface_hub --package openral-rskill"
            ) from exc

        _warn_unknown_benchmarks(manifest, source=repo_id)
        cls._check_provenance(manifest, source=repo_id)

        commit = manifest_path.parent.name
        pinned = commit if _COMMIT_SHA.fullmatch(commit) else revision
        log.info("rskill.download_snapshot", repo_id=repo_id, revision=pinned)
        try:
            from openral_rskill._vla_core import local_snapshot_dir  # noqa: PLC0415

            # local_snapshot_dir applies the offline cache-only lookup (#720).
            local_dir_str = local_snapshot_dir(
                repo_id,
                revision=pinned,
                ignore_patterns=(),
                cache_dir=str(cache_dir or _CACHE_HOME),
                force_download=force_download,
            )
        except Exception as exc:  # reason: typed by hub_download_error
            raise hub_download_error(exc, repo_id, "snapshot") from exc

        entry = InstalledRSkillEntry(
            repo_id=repo_id,
            version=manifest.version,
            revision=revision,
            local_dir=local_dir_str,
            manifest_path=str(manifest_path),
            license=manifest.license.value,
            role=manifest.role,
            embodiment_tags=manifest.embodiment_tags,
            installed_at=datetime.now(timezone.utc).isoformat(),
        )
        cls._register(entry, registry_path or DEFAULT_REGISTRY_PATH)

        log.info(
            "rskill.installed",
            repo_id=repo_id,
            version=manifest.version,
            license=manifest.license.value,
        )
        return cls(manifest=manifest, local_dir=Path(local_dir_str))

    @staticmethod
    def fetch_manifest(
        repo_id: str,
        *,
        revision: str | None = None,
        cache_dir: Path | None = None,
        force_download: bool = False,
    ) -> tuple[RSkillManifest, Path]:
        """Download and validate only an rSkill's ``rskill.yaml`` — never its weights.

        Lets a caller gate a Hub skill (kind, license, embodiment) before
        committing to the snapshot download; ``from_pretrained`` starts here.

        Args:
            repo_id: HF Hub repository, e.g. ``"openral/rskill-pick-cube-so100"``.
            revision: Git commit SHA or branch; ``None`` is the default branch.
            cache_dir: Override the default HF Hub cache directory.
            force_download: Re-download even if the file is cached.

        Returns:
            ``(manifest, path)`` — the validated manifest and its cached file.

        Raises:
            ROSConfigError: ``huggingface_hub`` is missing, the manifest is missing
                for good (a gated repo gets ``gated_repo_error``'s access message), or
                the manifest fails validation.
            ROSRuntimeError: The download failed in a way that may clear by itself.

        Example:
            >>> # manifest, path = rSkill.fetch_manifest("openral/rskill-pick-cube-so100")
        """
        try:
            from huggingface_hub import hf_hub_download  # noqa: PLC0415
        except ImportError as exc:
            raise ROSConfigError(
                f"fetching rSkill {repo_id!r} requires 'huggingface_hub'. "
                "Install it: uv add huggingface_hub --package openral-rskill"
            ) from exc
        log.info("rskill.fetch_manifest", repo_id=repo_id, revision=revision)
        try:
            path = hf_hub_download(
                repo_id=repo_id,
                filename="rskill.yaml",
                revision=revision,
                cache_dir=str(cache_dir or _CACHE_HOME),
                force_download=force_download,
            )
        except Exception as exc:  # reason: typed by hub_download_error
            raise hub_download_error(exc, repo_id, "rskill.yaml") from exc
        return parse_rskill_manifest(path, source=repo_id), Path(path)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        local_dir: Path | None = None,
        commercial_use: bool = True,
        source: str | None = None,
    ) -> rSkill:
        """Load an rSkill from a local ``rskill.yaml`` without network access.

        Does NOT register in the local registry.  Useful for offline development
        and testing.

        Args:
            path: Filesystem path to ``rskill.yaml``.
            local_dir: Directory containing the skill files (defaults to the
                directory that contains ``rskill.yaml``).
            commercial_use: ``False`` states that the weights are not used commercially
                here, so non-commercial ones need no acknowledgement: the scaffolder
                checks a manifest it just wrote and loads no weights.
            source: What errors and warnings call the manifest (default: its path).

        Returns:
            A validated ``rSkill`` instance.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ROSConfigError: If the manifest fails schema validation, the
                license blocks the deployment, or
                ``OPENRAL_REQUIRE_SIGNED_SKILLS=1`` and verification is
                unavailable (see ``_check_provenance``).

        Example:
            >>> # rSkill.from_yaml("/path/to/my-skill/rskill.yaml")
        """
        resolved = Path(path).resolve()
        source = source or str(resolved)
        manifest = parse_rskill_manifest(resolved, source=source)
        cls._check_license(
            manifest,
            commercial_use=_install_is_commercial(manifest, commercial_use=commercial_use),
        )
        cls._check_provenance(manifest, source=source)
        skill_dir = local_dir or resolved.parent
        cls._validate_eval_jsons(skill_dir)
        return cls(manifest=manifest, local_dir=skill_dir)

    # ── Registry helpers ───────────────────────────────────────────────────────

    @staticmethod
    def list_installed(registry_path: Path | None = None) -> list[InstalledRSkillEntry]:
        """Return all entries in the local skill registry.

        Args:
            registry_path: Override the default registry JSON path.

        Returns:
            List of ``InstalledRSkillEntry``, newest-first.

        Raises:
            ROSConfigError: If the registry file is corrupt (invalid JSON or schema).

        Example:
            >>> import tempfile, pathlib
            >>> empty = pathlib.Path(tempfile.mkdtemp()) / "registry.json"
            >>> result = rSkill.list_installed(registry_path=empty)
            >>> isinstance(result, list) and len(result) == 0
            True
        """
        reg = registry_path or DEFAULT_REGISTRY_PATH
        if not reg.exists():
            return []
        try:
            raw: list[dict[str, Any]] = json.loads(reg.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ROSConfigError(f"Corrupt skill registry at {reg}: {exc}") from exc
        entries = [InstalledRSkillEntry.model_validate(r) for r in raw]
        # newest-first
        return sorted(entries, key=lambda e: e.installed_at, reverse=True)

    @staticmethod
    def uninstall(repo_id: str, registry_path: Path | None = None) -> bool:
        """Remove a skill from the local registry (does NOT delete cached weights).

        Args:
            repo_id: The HF Hub repository identifier to remove.
            registry_path: Override the default registry JSON path.

        Returns:
            ``True`` if the entry was found and removed, ``False`` if not found.

        Example:
            >>> rSkill.uninstall("openral/rskill-pick-cube-so100")
            False
        """
        reg = registry_path or DEFAULT_REGISTRY_PATH
        if not reg.exists():
            return False
        try:
            raw: list[dict[str, Any]] = json.loads(reg.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        before = len(raw)
        raw = [r for r in raw if r.get("repo_id") != repo_id]
        if len(raw) == before:
            return False
        reg.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        log.info("rskill.uninstalled", repo_id=repo_id)
        return True

    @staticmethod
    def check_dispatchable(manifest: RSkillManifest) -> None:
        """Refuse a manifest the ExecuteRskill runner cannot dispatch.

        Only ``EXECUTE_RSKILL_KINDS`` (policies and wrapped ROS servers) run on
        the S1 dispatch path. Detectors and segmenters are S1-rate perception
        producers; vlm / reward / playbook are S2 components the reasoner
        queries or reads. An actuating skill tagged with the ``"any"`` wildcard
        is refused too: it would otherwise pass ``check_embodiment_tags`` on
        every robot, while the reasoner palette (no wildcard) never offers it.
        So is a wrapped ROS interface that is not on the reviewed list
        (``RosIntegration.kernel_bypass``), because the safety kernel might not see the
        motion. So is one that sets ``envelope``: the kernel does not enforce a skill's own
        limits, so running it would ignore limits its author relies on.
        A refusal here means a skill reached dispatch around the palette.
        Logged as ``rskill.dispatch_refused``.

        Args:
            manifest: The skill's validated manifest.

        Raises:
            ROSCapabilityMismatch: If ``manifest.kind`` is not dispatchable, or an
                actuating kind declares the ``"any"`` embodiment wildcard, or the
                wrapped ROS interface is not on the reviewed list, or the manifest
                sets ``envelope``.

        Example:
            >>> from openral_core import RSkillManifest
            >>> vla = RSkillManifest.from_yaml("rskills/smolvla-libero/rskill.yaml")
            >>> rSkill.check_dispatchable(vla)
            >>> vlm = RSkillManifest.from_yaml("rskills/qwen35-4b-nf4/rskill.yaml")
            >>> rSkill.check_dispatchable(vlm)
            Traceback (most recent call last):
            ...
            openral_core.exceptions.ROSCapabilityMismatch: ...
        """
        if manifest.kind not in EXECUTE_RSKILL_KINDS:
            reason = (
                f"kind={manifest.kind!r} (role={manifest.role!r}); only "
                f"{sorted(EXECUTE_RSKILL_KINDS)} are dispatched via ExecuteRskill"
            )
        elif _EMBODIMENT_ANY_TAG in manifest.embodiment_tags:
            reason = (
                f"kind={manifest.kind!r} actuates a robot but declares embodiment_tags "
                f"{manifest.embodiment_tags!r}; the {_EMBODIMENT_ANY_TAG!r} wildcard is for "
                "perception and playbook kinds, so an actuating skill must name the "
                "embodiments it targets"
            )
        elif (ros := manifest.ros_integration) is not None and ros.kernel_bypass:
            reason = ros.kernel_bypass
        elif manifest.envelope is not None:
            reason = (
                "it sets 'envelope', and the safety kernel does not enforce a skill's own "
                "limits: it would run at the robot's. Put the tighter limits in the deploy "
                "scene's 'safety' block, which the kernel does enforce, and remove "
                "'envelope' from rskill.yaml"
            )
        else:
            return
        log.warning(
            "rskill.dispatch_refused",
            rskill_id=manifest.name,
            kind=manifest.kind,
            embodiment_tags=list(manifest.embodiment_tags),
        )
        raise ROSCapabilityMismatch(f"rSkill {manifest.name!r} is not dispatchable: {reason}")

    @staticmethod
    def check_embodiment_tags(
        manifest: RSkillManifest,
        robot_capabilities: RobotCapabilities,
    ) -> None:
        """Verify the manifest's embodiment tags intersect the robot's.

        Embodiment-agnostic rSkills declare the explicit wildcard
        ``embodiment_tags: ["any"]`` — perception kinds (detector /
        vlm / reward) and ``playbook`` decision procedures — and run on any
        robot. Agnosticism is declared, not derived: the manifest validator
        rejects an empty tag list, so emptiness never silently means match-any.
        Used by ``check_capabilities`` and by the per-section presenter in
        ``openral_detect.check_single_rskill``.

        Raises:
            ROSCapabilityMismatch: If the tag sets are disjoint.
        """
        skill_tags = set(manifest.embodiment_tags)
        if _EMBODIMENT_ANY_TAG in skill_tags:
            return
        robot_tags = set(robot_capabilities.embodiment_tags)
        if not skill_tags.intersection(robot_tags):
            raise ROSCapabilityMismatch(
                f"rSkill '{manifest.name}' requires embodiment tag(s) "
                f"{sorted(skill_tags)}, but robot only has {sorted(robot_tags)}."
            )

    @staticmethod
    def check_capability_flags(
        manifest: RSkillManifest,
        robot_capabilities: RobotCapabilities,
    ) -> None:
        """Verify every ``manifest.capabilities_required`` flag.

        Raises:
            ROSCapabilityMismatch: On the first unsatisfied flag or
                unknown field name.
        """
        for flag, required_value in manifest.capabilities_required.items():
            robot_value = getattr(robot_capabilities, flag, None)
            if robot_value is None:
                raise ROSCapabilityMismatch(
                    f"rSkill '{manifest.name}' requires capability flag '{flag}', "
                    "which is not a known field of RobotCapabilities."
                )
            if isinstance(required_value, bool):
                if not robot_value:
                    raise ROSCapabilityMismatch(
                        f"rSkill '{manifest.name}' requires '{flag}=True', "
                        f"but robot reports '{flag}={robot_value}'."
                    )
            elif isinstance(required_value, (int, float)) and float(robot_value) < float(
                required_value
            ):
                raise ROSCapabilityMismatch(
                    f"rSkill '{manifest.name}' requires '{flag}>={required_value}', "
                    f"but robot reports '{flag}={robot_value}'."
                )

    @staticmethod
    def check_runtime(
        manifest: RSkillManifest,
        robot_capabilities: RobotCapabilities,
        *,
        compute: ComputeSpec | None = None,
    ) -> None:
        """Verify the manifest's runtime is in the robot's supported set.

        Reads ``gpu_supported_runtimes`` from *compute* when provided (the
        preferred path after the ``ComputeSpec`` split); falls back to the
        same field on *robot_capabilities* for legacy callers.  Skipped when
        the resolved list is empty (host not yet probed — treat as unknown).

        Raises:
            ROSCapabilityMismatch: If the runtime is not supported.
        """
        supported_runtimes = (
            compute.gpu_supported_runtimes
            if compute is not None
            else getattr(robot_capabilities, "gpu_supported_runtimes", [])
        )
        if supported_runtimes and manifest.runtime not in supported_runtimes:
            raise ROSCapabilityMismatch(
                f"rSkill '{manifest.name}' requires runtime "
                f"'{manifest.runtime.value}', but robot only supports "
                f"{[r.value for r in supported_runtimes]}."
            )

    @staticmethod
    def check_quantization_dtype(
        manifest: RSkillManifest,
        robot_capabilities: RobotCapabilities,
        *,
        compute: ComputeSpec | None = None,
    ) -> None:
        """Verify the manifest's quantization dtype is in the robot's set.

        Reads ``gpu_supported_dtypes`` from *compute* when provided; falls
        back to *robot_capabilities* for legacy callers.  Skipped when the
        resolved list is empty.

        Raises:
            ROSCapabilityMismatch: If the dtype is not supported.
        """
        supported_dtypes = (
            compute.gpu_supported_dtypes
            if compute is not None
            else getattr(robot_capabilities, "gpu_supported_dtypes", [])
        )
        if supported_dtypes and manifest.quantization.dtype not in supported_dtypes:
            raise ROSCapabilityMismatch(
                f"rSkill '{manifest.name}' requires quantization dtype "
                f"'{manifest.quantization.dtype.value}', but robot only supports "
                f"{[d.value for d in supported_dtypes]}."
            )

    @staticmethod
    def check_capabilities(
        manifest: RSkillManifest,
        robot_capabilities: RobotCapabilities,
        *,
        compute: ComputeSpec | None = None,
    ) -> None:
        """Verify that the robot satisfies the rSkill's capability requirements.

        Composition of ``check_embodiment_tags``,
        ``check_capability_flags``, ``check_runtime``, and
        ``check_quantization_dtype`` — raises on the first mismatch.
        Pass ``compute=robot.compute_edge or robot.compute_local`` to enable
        runtime / dtype checks against the robot's ``ComputeSpec``.

        Args:
            manifest: The rSkill manifest to check.
            robot_capabilities: The target robot's declared capabilities.
            compute: Optional compute spec resolved from the deployment tier
                (``RobotDescription.compute_edge`` falling back to
                ``RobotDescription.compute_local``).  When
                ``None``, runtime and dtype checks are skipped if the legacy
                capability fields are also absent.

        Raises:
            ROSCapabilityMismatch: If any required capability is not satisfied
                or if embodiment tags do not intersect.

        Example:
            >>> from openral_core.schemas import RobotCapabilities
            >>> caps = RobotCapabilities(embodiment_tags=["so100_follower"])
            >>> # rSkill.check_capabilities(manifest, caps)  # raises if mismatch
        """
        rSkill.check_embodiment_tags(manifest, robot_capabilities)
        rSkill.check_capability_flags(manifest, robot_capabilities)
        rSkill.check_runtime(manifest, robot_capabilities, compute=compute)
        rSkill.check_quantization_dtype(manifest, robot_capabilities, compute=compute)

    @staticmethod
    def check_sensors(
        manifest: RSkillManifest,
        robot_sensors: list[SensorSpec],
    ) -> None:
        """Verify the robot exposes every sensor the rSkill requires.

        Resolves each ``SensorRequirement`` against
        ``robot_sensors`` per the rules documented on
        ``SensorRequirement``:

        * If a requirement carries a ``vla_feature_key``, exactly one robot
          sensor must expose that key, with matching modality, and meeting
          any specified ``min_width`` / ``min_height`` minimum.
        * Otherwise, the robot must expose at least ``count`` sensors of
          the requested modality, each meeting any resolution minimum.

        Args:
            manifest: The rSkill manifest whose ``sensors_required`` to check.
            robot_sensors: The robot's declared ``SensorSpec`` list
                (typically ``RobotDescription.sensors``).

        Raises:
            ROSCapabilityMismatch: If any requirement is not satisfied.

        Example:
            >>> from openral_core import SensorSpec, SensorModality
            >>> robot = [
            ...     SensorSpec(
            ...         name="cam", modality=SensorModality.RGB, frame_id="world", rate_hz=20.0
            ...     )
            ... ]
            >>> # rSkill.check_sensors(manifest, robot)  # raises if mismatch
        """
        for req in manifest.sensors_required:
            cls = rSkill  # for the raised-error name; statically rSkill here
            if req.vla_feature_key is not None:
                cls._match_keyed_sensor(manifest.name, req, robot_sensors)
            else:
                cls._match_modality_count(manifest.name, req, robot_sensors)

    @staticmethod
    def check_compatibility(
        manifest: RSkillManifest,
        robot: RobotDescription,
        *,
        scene_gripper_convention: str | None = None,
    ) -> None:
        """Run every rSkill ↔ robot compatibility check in one call.

        This is the umbrella entry point — combines
        ``check_capabilities`` (embodiment tags + boolean / numeric
        capability flags) and ``check_sensors`` (sensor requirements
        against ``robot.sensors``). Use this from runtime code that has the
        full ``RobotDescription``; the two narrower methods remain for
        cases where only one half is available.

        Args:
            manifest: The rSkill manifest to check.
            robot: The target robot's full description.
            scene_gripper_convention: The gripper encoding the simulated
                scene's environment consumes (``SCENES.meta(id)
                ["gripper_convention"]``), which overrides the end effectors'
                own; ``None`` for a real robot or a bare twin.

        Raises:
            ROSCapabilityMismatch: If embodiment tags mismatch, a capability
                flag is unsatisfied, any sensor requirement fails, or the
                gripper encodings differ.

        Example:
            >>> # rSkill.check_compatibility(manifest, robot)
        """
        rSkill.check_capabilities(
            manifest, robot.capabilities, compute=robot.compute_edge or robot.compute_local
        )
        rSkill.check_sensors(manifest, robot.sensors)
        rSkill.check_gripper_conventions(
            manifest, robot, scene_gripper_convention=scene_gripper_convention
        )

    @staticmethod
    def check_gripper_conventions(
        manifest: RSkillManifest,
        robot: RobotDescription,
        *,
        scene_gripper_convention: str | None = None,
    ) -> None:
        """Refuse a skill whose gripper encoding differs from the end effector it drives.

        A ``GRIPPER_*`` value reaches the HAL unconverted, so the skill's
        ``gripper_convention`` (on its ``GRIPPER_*`` actuator) must equal the
        target end effector's ``command_convention`` — or, in a simulated
        scene, the encoding the scene's environment consumes. The targets are
        the gripper action slots, explicit or expanded from
        ``action_contract.representation``; a skill with neither must match
        every actuated gripper end effector it could address. Both sides must
        be declared — an undeclared encoding is a mismatch, never a guess.

        Args:
            manifest: The rSkill manifest to check.
            robot: The target robot's full description.
            scene_gripper_convention: Overrides every end effector's
                ``command_convention`` (see ``check_compatibility``).

        Raises:
            ROSCapabilityMismatch: When a gripper actuator or slot has no
                declared convention, a slot names an unknown end effector,
                the end effector declares no ``command_convention``, or the
                two conventions differ.

        Example:
            >>> from openral_core import RobotDescription, RSkillManifest
            >>> skill = RSkillManifest.from_yaml("rskills/xr1-robocasa365/rskill.yaml")
            >>> robot = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
            >>> rSkill.check_gripper_conventions(skill, robot)  # same encoding: no raise
        """
        declared, targets = rSkill._gripper_targets(manifest, robot)
        if not targets:
            return

        ees = {ee.name: ee for ee in robot.end_effectors}
        grippers = [ee for ee in robot.end_effectors if ee.actuated and ee.kind != "tool"]
        for mode, ee_name in targets:
            conventions = declared.get(mode, set())
            if len(conventions) != 1:
                raise ROSCapabilityMismatch(
                    f"rSkill '{manifest.name}' emits {mode.value} but declares "
                    + (
                        "no gripper_convention for it"
                        if not conventions
                        else f"conflicting gripper_conventions {sorted(conventions)}"
                    )
                    + f"; add one actuators_required entry of kind {mode.value!r} with "
                    "control_mode_semantics.gripper_convention."
                )
            (convention,) = conventions
            if ee_name is not None:
                if ee_name not in ees:
                    raise ROSCapabilityMismatch(
                        f"rSkill '{manifest.name}' addresses gripper end effector "
                        f"{ee_name!r}; robot '{robot.name}' declares {sorted(ees) or '<none>'}."
                    )
                candidates = [ees[ee_name]]
            else:
                candidates = grippers
            if not candidates:
                raise ROSCapabilityMismatch(
                    f"rSkill '{manifest.name}' emits {mode.value} but robot '{robot.name}' "
                    "has no actuated gripper end effector."
                )
            for ee in candidates:
                consumed = scene_gripper_convention or ee.command_convention
                if consumed != convention:
                    where = (
                        "this scene's environment"
                        if scene_gripper_convention
                        else f"robot '{robot.name}' end effector {ee.name!r}"
                    )
                    raise ROSCapabilityMismatch(
                        f"rSkill '{manifest.name}' emits {mode.value} as {convention!r} but "
                        f"{where} consumes {consumed or '<undeclared>'!r}; the value reaches "
                        "the HAL unconverted, so the encodings must match."
                    )

    @staticmethod
    def _gripper_targets(
        manifest: RSkillManifest, robot: RobotDescription
    ) -> tuple[dict[ControlMode, set[str]], list[tuple[ControlMode, str | None]]]:
        """(declared conventions per gripper mode, (mode, ee) for each gripper output)."""
        gripper_modes = (ControlMode.GRIPPER_POSITION, ControlMode.GRIPPER_BINARY)
        declared: dict[ControlMode, set[str]] = {}
        for act in manifest.actuators_required:
            if act.kind in gripper_modes:
                convention = act.control_mode_semantics.gripper_convention
                declared.setdefault(act.kind, set()).add(str(convention))
        contract = manifest.action_contract
        slots = contract.slots if contract is not None else None
        if not slots and contract is not None and contract.representation is not None:
            slots = canonical_slots_for_representation(
                contract.representation, dim=contract.dim, description=robot
            )
        if not slots:
            return declared, [(mode, None) for mode in declared]
        return declared, [
            (slot.control_mode, slot.ee)
            for slot in slots
            if slot.control_mode in gripper_modes and not slot.discard
        ]

    # ── Sensor-match helpers ──────────────────────────────────────────────────

    @staticmethod
    def _match_keyed_sensor(
        skill_name: str,
        req: SensorRequirement,
        robot_sensors: list[SensorSpec],
    ) -> None:
        """Check a requirement that pins a specific ``vla_feature_key``."""
        matches = [s for s in robot_sensors if s.vla_feature_key == req.vla_feature_key]
        if not matches:
            available = sorted(s.vla_feature_key for s in robot_sensors if s.vla_feature_key)
            raise ROSCapabilityMismatch(
                f"rSkill '{skill_name}' requires sensor with vla_feature_key="
                f"{req.vla_feature_key!r}; robot exposes {available or '<none>'}. "
                "sensors_required names robot slots; map a slot to the checkpoint's own "
                "key with image_preprocessing.aliases (e.g. aliases: {top: context})."
            )
        sensor = matches[0]
        # SensorSpec uses ``use_enum_values=True`` so .modality is a plain string.
        sensor_modality = (
            sensor.modality.value if hasattr(sensor.modality, "value") else sensor.modality
        )
        req_modality = req.modality.value if hasattr(req.modality, "value") else req.modality
        if sensor_modality != req_modality:
            raise ROSCapabilityMismatch(
                f"rSkill '{skill_name}' sensor {req.vla_feature_key!r} requires "
                f"modality={req_modality!r} but robot sensor {sensor.name!r} is "
                f"{sensor_modality!r}."
            )
        rSkill._check_resolution(skill_name, req, sensor)

    @staticmethod
    def _match_modality_count(
        skill_name: str,
        req: SensorRequirement,
        robot_sensors: list[SensorSpec],
    ) -> None:
        """Check a requirement of the form 'N sensors of modality X'."""
        req_modality = req.modality.value if hasattr(req.modality, "value") else req.modality
        matches: list[SensorSpec] = []
        for s in robot_sensors:
            sensor_modality = s.modality.value if hasattr(s.modality, "value") else s.modality
            if sensor_modality != req_modality:
                continue
            try:
                rSkill._check_resolution(skill_name, req, s)
            except ROSCapabilityMismatch:
                continue
            matches.append(s)
        if len(matches) < req.count:
            raise ROSCapabilityMismatch(
                f"rSkill '{skill_name}' requires {req.count} sensor(s) of "
                f"modality={req_modality!r}"
                + (
                    f" with min resolution {req.min_width}x{req.min_height}"
                    if req.min_width or req.min_height
                    else ""
                )
                + f"; robot provides {len(matches)} matching sensor(s)."
            )

    @staticmethod
    def _check_resolution(
        skill_name: str,
        req: SensorRequirement,
        sensor: SensorSpec,
    ) -> None:
        """Raise if ``sensor`` does not meet ``req``'s width / height minima."""
        if req.min_width is None and req.min_height is None:
            return
        intr = sensor.intrinsics
        if intr is None:
            raise ROSCapabilityMismatch(
                f"rSkill '{skill_name}' requires resolution >= "
                f"{req.min_width or 0}x{req.min_height or 0} but sensor "
                f"{sensor.name!r} has no intrinsics declared."
            )
        if req.min_width is not None and intr.width < req.min_width:
            raise ROSCapabilityMismatch(
                f"rSkill '{skill_name}' requires width >= {req.min_width} but "
                f"sensor {sensor.name!r} has width={intr.width}."
            )
        if req.min_height is not None and intr.height < req.min_height:
            raise ROSCapabilityMismatch(
                f"rSkill '{skill_name}' requires height >= {req.min_height} but "
                f"sensor {sensor.name!r} has height={intr.height}."
            )

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _check_license(manifest: RSkillManifest, *, commercial_use: bool) -> None:
        """Enforce license posture guards (CLAUDE.md §1.9).

        In a commercial deployment, refuses every posture that does not clear
        commercial use unless ``OPENRAL_ALLOW_NONCOMMERCIAL`` is ``"1"``: the
        non-commercial ones (GR00T N1-N1.6, RLDX-1), ``proprietary`` (vendor
        terms, e.g. SAM 3), ``llama2`` and ``unknown``. The block is driven by
        ``license_blocks_loading``, so a new restricted posture is gated without a
        branch here. Outside a commercial deployment ``proprietary``,
        ``llama2`` and ``unknown`` weights load with a warning.

        Args:
            manifest: The rSkill manifest whose license to check.
            commercial_use: Whether the calling deployment is commercial.

        Raises:
            ROSConfigError: If the license blocks commercial deployment.
        """
        lic = manifest.license
        if manifest.is_commercial_use_allowed:
            return
        event, terms, note = _RESTRICTED_LICENSE_TEXT.get(lic, _NON_COMMERCIAL_TEXT)
        if license_blocks_loading(lic, commercial_deployment=commercial_use):
            raise ROSConfigError(
                f"rSkill '{manifest.name}' uses {terms} "
                f"(license posture '{lic.value}'). "
                "Commercial deployment is blocked per CLAUDE.md §1.9. "
                f"For research use, or once you hold the rights to use these weights, "
                f"set: export {ALLOW_NONCOMMERCIAL_ENV}=1"
            )
        log.warning(event, repo=manifest.name, license=lic.value, note=note)

    @staticmethod
    def _check_provenance(manifest: RSkillManifest, *, source: str) -> None:
        """Surface the absence of signature verification, and optionally fail closed.

        CLAUDE.md §3 describes sigstore-signed skills whose loaders "verify before
        activation", but that control is **not yet implemented**: there
        is no signature field on the manifest and no verification step here.  This
        guard makes that gap explicit per CLAUDE.md §1.2 (truth over plausibility)
        and §1.4 (explicit beats implicit):

        - Always emits a structured ``rskill.unverified_provenance`` warning so the
          missing control is observable in logs/traces, not silently assumed.
        - When ``OPENRAL_REQUIRE_SIGNED_SKILLS=1`` it raises, letting
          security-conscious deployments fail closed rather than load weights of
          unverified provenance.

        Args:
            manifest: The rSkill manifest being loaded.
            source: HF repo id or local path the skill is loaded from (for logs).

        Raises:
            ROSConfigError: If ``OPENRAL_REQUIRE_SIGNED_SKILLS`` is set to ``"1"``.
        """
        if os.environ.get(_REQUIRE_SIGNED_ENV, "0") == "1":
            raise ROSConfigError(
                f"rSkill '{manifest.name}' cannot be verified: signature verification "
                "is not yet implemented, and "
                f"{_REQUIRE_SIGNED_ENV}=1 requires verified provenance. "
                f"Refusing to load '{source}'. Unset {_REQUIRE_SIGNED_ENV} to load "
                "unverified skills at your own risk."
            )
        log.warning(
            "rskill.unverified_provenance",
            repo=manifest.name,
            source=source,
            note="Skill signatures are NOT verified; weights are trusted on "
            "HF Hub transport security only. Pin a revision SHA and treat *.pt weights "
            "as untrusted code.",
        )

    @staticmethod
    def _validate_eval_jsons(skill_dir: Path) -> None:
        """Validate every ``<skill_dir>/eval/*.json`` against ``RSkillEvalResult``.

        CLAUDE.md §3 rSkill packaging lists ``eval/`` as required packaging for an rSkill;
        this guard turns a malformed benchmark JSON into a typed
        ``ROSConfigError`` at load time instead of a downstream surprise
        when ``openral benchmark report`` walks the same files.

        Args:
            skill_dir: Directory containing the rSkill (parent of ``eval/``).

        Raises:
            ROSConfigError: If any JSON fails ``RSkillEvalResult`` validation.
        """
        eval_dir = skill_dir / "eval"
        if not eval_dir.is_dir():
            return
        for json_path in sorted(eval_dir.glob("*.json")):
            try:
                RSkillEvalResult.from_json(str(json_path))
            except ValidationError as exc:
                raise ROSConfigError(f"invalid skill eval JSON at {json_path}: {exc}") from exc
            except json.JSONDecodeError as exc:
                raise ROSConfigError(f"malformed JSON at {json_path}: {exc}") from exc

    @staticmethod
    def _register(entry: InstalledRSkillEntry, registry_path: Path) -> None:
        """Append or update an entry in the local JSON registry.

        An existing entry with the same ``repo_id`` is replaced in-place.

        Args:
            entry: The skill entry to write.
            registry_path: Absolute path to the registry JSON file.
        """
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        raw: list[dict[str, Any]] = []
        if registry_path.exists():
            try:
                raw = json.loads(registry_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                log.warning("rskill.registry_corrupt", path=str(registry_path))
                raw = []
        # Replace existing entry with same repo_id.
        raw = [r for r in raw if r.get("repo_id") != entry.repo_id]
        raw.append(entry.model_dump())
        registry_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    # ── Repr ───────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        """Return a concise developer representation."""
        return (
            f"rSkill(name={self.manifest.name!r}, "
            f"version={self.manifest.version!r}, "
            f"license={self.manifest.license.value!r})"
        )


# ── URI helpers used by VLA adapters ──────────────────────────────────────────


def resolve_rskill_local_dir(uri: str) -> Path | None:
    """Return the on-disk directory of an in-tree rSkill, or ``None``.

    The argument is a bare rSkill reference (``smolvla-libero``,
    ``rskills/smolvla-libero``, ``OpenRAL/rskill-smolvla-franka_panda-libero_spatial``, …).
    Walks the same candidate forms ``_candidate_local_paths`` produces
    and returns the first one that is a directory containing an
    ``rskill.yaml``. Resolves to an absolute path when found.

    Used by ``openral benchmark run`` to write the ``RSkillEvalResult``
    JSON into ``<skill_dir>/eval/<benchmark_id>.json`` regardless of the
    user's cwd or which URI form they typed. A Hub repo id resolves the way
    ``load_rskill_manifest`` does — to the in-tree manifest whose ``name`` it
    is — so both agree on which skill directory a Hub id means. Hub-only
    references resolve to ``None`` and the caller is expected to fall back to
    a cwd-relative default.
    """
    for candidate in _candidate_local_paths(uri):
        if candidate.is_dir() and (candidate / "rskill.yaml").is_file():
            return candidate.resolve()
    if "/" in uri:
        intree_path = _intree_manifest_path_by_name(uri)
        if intree_path is not None:
            return intree_path.parent.resolve()
    return None


def _candidate_local_paths(uri: str) -> list[Path]:
    """Enumerate candidate on-disk locations for a bare rSkill reference.

    The argument may be a path-like string (``rskills/smolvla-libero``,
    ``rskills/smolvla-libero/rskill.yaml``) or an HF Hub repo id
    (``OpenRAL/rskill-smolvla-franka_panda-libero_spatial``). For each form we generate the
    file/dir paths to probe, both as-given (cwd-relative) and re-rooted at
    the OpenRAL repo so configs work regardless of the caller's cwd.
    """
    forms: list[Path] = []

    def add(p: Path) -> None:
        forms.append(p)
        forms.append(p / "rskill.yaml")

    candidate = Path(uri)
    add(candidate)

    # Re-anchor at the repo root so ``rskills/<name>`` works from any cwd.
    repo_root = intree_repo_root()
    if repo_root is not None:
        add(repo_root / candidate)
        # Bare-name form: ``smolvla-libero`` → ``<repo>/rskills/smolvla-libero``.
        # The HF Hub form ``<org>/rskill-<name>`` resolves by manifest ``name`` in
        # ``load_rskill_manifest`` (``_intree_manifest_path_by_name``): in-tree
        # directory names do not follow the repo id.
        if "/" not in uri:
            add(repo_root / "rskills" / candidate)

    return forms


def discover_intree_rskills() -> list[tuple[str, RSkillManifest]]:
    """Walk the in-tree ``rskills/`` directory and return ``(name, manifest)`` pairs.

    Skipped on stderr-reported errors so a malformed local manifest does
    not break the listing. Sorted alphabetically by directory name. No
    HF Hub network call.

    Returns:
        List of ``(rskill_name, manifest)`` tuples, one per
        ``rskills/<name>/rskill.yaml`` on disk.
    """
    repo_root = intree_repo_root()
    if repo_root is None:
        return []
    rskills_dir = repo_root / "rskills"
    if not rskills_dir.is_dir():
        return []

    out: list[tuple[str, RSkillManifest]] = []
    for child in sorted(rskills_dir.iterdir()):
        if not child.is_dir() or not (child / "rskill.yaml").is_file():
            continue
        try:
            manifest = load_rskill_manifest(child.name)
        except (ROSError, ValueError) as exc:
            print(f"  {child.name}: {exc}", file=sys.stderr)
            continue
        out.append((child.name, manifest))
    return out


REPO_ROOT_ENV = "OPENRAL_REPO_ROOT"
"""Env var naming the OpenRAL checkout whose ``robots/`` + ``rskills/`` trees to use."""


def repo_root_override() -> Path | None:
    """The checkout ``$OPENRAL_REPO_ROOT`` names, when it holds ``robots/`` + ``rskills/``.

    The one validity rule the CLI (``openral_cli.deploy_sim.repo_root_from``, which
    refuses an invalid override), the deploy launch's skill tree and the in-tree
    resolution here share. Returns ``None`` when unset or invalid.
    """
    env_root = os.environ.get(REPO_ROOT_ENV)
    if not env_root:
        return None
    candidate = Path(env_root).expanduser().resolve()
    if (candidate / "robots").is_dir() and (candidate / "rskills").is_dir():
        return candidate
    return None


def intree_repo_root() -> Path | None:
    """The checkout in-tree rSkills resolve from: ``repo_root_override()``, else this package's."""
    return repo_root_override() or find_repo_root_from(Path(__file__))


_TOP_LEVEL_NAME_LINE = re.compile(r"^name:.*$", re.MULTILINE)


def manifest_paths_by_name(roots: Iterable[str | Path]) -> dict[str, Path]:
    """Map each ``<root>/*/rskill.yaml``'s top-level ``name`` to its path; first match wins.

    Roots are searched in order and their skill directories in sorted order, so
    an earlier search path shadows a later one: the precedence the reasoner's
    palette seed applies over the same ``rskill_search_paths``. Only each file's
    top-level ``name:`` line is read (a one-line YAML parse, ~ms for a whole
    tree), never the schema: a manifest that fails validation is still found
    by its name, so the caller's typed parse reports its real error instead of
    the id looking unknown, or falling through to a published Hub copy.
    Unreadable files and files without a ``name:`` line are skipped.

    Args:
        roots: Directories holding ``<skill>/rskill.yaml``; missing ones are skipped.

    Returns:
        ``{name: path}``.

    Example:
        >>> index = manifest_paths_by_name(["rskills"])
        >>> index["OpenRAL/rskill-smolvla-franka_panda-libero_spatial"].parent.name
        'smolvla-libero'
    """
    index: dict[str, Path] = {}
    for root in roots:
        for path in sorted(Path(root).glob("*/rskill.yaml")):
            try:
                match = _TOP_LEVEL_NAME_LINE.search(path.read_text(encoding="utf-8"))
                data = yaml.safe_load(match.group(0)) if match is not None else None
            except (OSError, yaml.YAMLError):
                continue
            name = data.get("name") if isinstance(data, dict) else None
            if isinstance(name, str):
                index.setdefault(name, path)
    return index


def _intree_manifest_path_by_name(name: str) -> Path | None:
    """The in-tree ``rskill.yaml`` whose ``name`` equals ``name``, without validating any.

    Uses ``manifest_paths_by_name`` over the checkout's ``rskills/``: a
    half-edited manifest whose name matches is returned (its typed parse then
    names the fault); one that doesn't match never breaks resolving another id.
    """
    repo_root = intree_repo_root()
    if repo_root is None:
        return None
    return manifest_paths_by_name([repo_root / "rskills"]).get(name)


def find_repo_root_from(start: Path) -> Path | None:
    """Locate the OpenRAL repo root by walking up from ``start``.

    Returns the first parent directory that contains both ``pyproject.toml``
    and a ``rskills/`` directory, or ``None`` if no such ancestor exists.
    """
    here = start.resolve()
    for ancestor in (here, *here.parents):
        if (ancestor / "pyproject.toml").is_file() and (ancestor / "rskills").is_dir():
            return ancestor
    return None


SKILL_ONLY_EMBODIMENT_TAGS: frozenset[str] = frozenset({"any", "custom", "multi"})
"""Embodiment tags valid on an rSkill manifest that no robot declares: the
``any`` wildcard, the ``custom`` escape hatch and the ``multi`` name aggregate."""


def intree_embodiment_tags() -> frozenset[str]:
    """Return the embodiment tags an in-tree rSkill manifest may declare.

    ``SKILL_ONLY_EMBODIMENT_TAGS`` plus every
    ``capabilities.embodiment_tags`` entry of the checkout's
    ``robots/*/robot.yaml``. ``openral_core.EmbodimentTag`` is an open id, so
    this is the typo guard the ``openral rskill new`` scaffolder and CI use.
    Without a checkout only ``SKILL_ONLY_EMBODIMENT_TAGS`` is returned.
    """
    tags = set(SKILL_ONLY_EMBODIMENT_TAGS)
    repo_root = intree_repo_root()
    if repo_root is not None:
        for path in sorted((repo_root / "robots").glob("*/robot.yaml")):
            tags.update(RobotDescription.from_yaml(str(path)).capabilities.embodiment_tags)
    return frozenset(tags)


def known_benchmark_ids() -> frozenset[str] | None:
    """Return the benchmark ids the checkout defines, or ``None`` without one.

    The ``benchmarks/*.yaml`` suite stems plus the ``scenes/benchmark/*.yaml``
    scene stems (which include the task-level ``aloha_insertion`` /
    ``aloha_transfer_cube`` ids). ``openral_core.BenchmarkName`` is an open id;
    this is the set ``RSkillManifest.benchmarks`` keys are checked against.
    """
    repo_root = intree_repo_root()
    if repo_root is None:
        return None
    return frozenset(
        p.stem for d in ("benchmarks", "scenes/benchmark") for p in (repo_root / d).glob("*.yaml")
    )


def _warn_unknown_benchmarks(manifest: RSkillManifest, *, source: str) -> None:
    """Warn (never fail) when a manifest cites a benchmark the checkout lacks.

    A Hub manifest may cite a suite added after this checkout, or be installed
    with no checkout at all, so an unknown key is surfaced, not refused.
    """
    known = known_benchmark_ids()
    unknown = sorted(set(manifest.benchmarks) - known) if known is not None else []
    if unknown:
        log.warning("rskill.unknown_benchmarks", repo=manifest.name, source=source, unknown=unknown)


def validate_skill_ref(raw: str) -> str:
    """Validate and return a bare rSkill reference unchanged.

    Accepts any non-empty string that does not carry an explicit URI scheme:
    a bare name (``"smolvla-libero"``), a path (``"rskills/smolvla-libero"``),
    or an HF repo id (``"OpenRAL/rskill-smolvla-franka_panda-libero_spatial"``). Rejects inputs
    that carry a known scheme (``hf://``, ``local://``, ``file://``, etc.)
    so callers are never silently handed a non-rSkill URI.

    Args:
        raw: The user-supplied reference. Must be non-empty and carry no
            explicit URI scheme.

    Returns:
        The trimmed reference string unchanged.

    Raises:
        ROSConfigError: If ``raw`` is empty / whitespace-only or carries
            a known URI scheme.

    Example:
        >>> validate_skill_ref("smolvla-libero")
        'smolvla-libero'
        >>> validate_skill_ref("rskills/smolvla-libero")
        'rskills/smolvla-libero'
    """
    cleaned = raw.strip()
    if not cleaned:
        raise ROSConfigError("rskill reference must be a non-empty string")
    for bad in ("hf://", "local://", "file://", "http://", "https://"):
        if cleaned.startswith(bad):
            raise ROSConfigError(
                f"rskill reference {raw!r} carries a {bad!r} scheme; pass a "
                "bare rSkill name or path (rskills/<name>) instead. "
                "The sim layer rejects raw URI schemes by design — weights "
                "must come from an rSkill manifest."
            )
    return cleaned


def gated_repo_error(repo_id: str, exc: BaseException) -> ROSConfigError | None:
    """Map a Hub download failure on a gated (OpenRAL Pro) repo to an actionable error.

    Returns a ``ROSConfigError`` telling the user to request access when ``exc``
    is a ``GatedRepoError`` (what ``huggingface_hub`` raises for a gated repo the
    token has no access to). Returns ``None`` for anything else (private or
    missing repos, network errors), so the caller keeps its existing handling.
    Pure: no network call, so it can never raise from inside a caller's
    ``except``. Hub gating is the enforcement; this only explains it.

    Args:
        repo_id: HF Hub repository id that failed to download.
        exc: The exception raised by ``hf_hub_download`` / ``snapshot_download``.

    Returns:
        The "request access" ``ROSConfigError``, or ``None`` when the repo is not gated.

    Example:
        >>> import httpx
        >>> from huggingface_hub.errors import GatedRepoError
        >>> resp = httpx.Response(403, request=httpx.Request("GET", "https://huggingface.co"))
        >>> err = gated_repo_error("OpenRAL/rskill-x", GatedRepoError("403", response=resp))
        >>> "request access at https://huggingface.co/OpenRAL/rskill-x" in str(err)
        True
        >>> gated_repo_error("OpenRAL/rskill-x", OSError("disk full")) is None
        True
    """
    try:
        from huggingface_hub.errors import GatedRepoError  # noqa: PLC0415
    except ImportError:  # reason: huggingface_hub absent — nothing can be gated
        return None
    if not isinstance(exc, GatedRepoError):
        return None
    return ROSConfigError(
        f"OpenRAL Pro rSkill '{repo_id}' is gated — request access at "
        f"https://huggingface.co/{repo_id} (signed in to the Hub as the account whose "
        "token this machine uses)."
    )


_HTTP_UNAUTHORIZED = 401
_HUB_REPO_IN_URL = re.compile(
    r"huggingface\.co/(?:api/(?:models|datasets|spaces)/)?([\w.-]+/[\w.-]+)"
)


def missing_resource_cause(exc: BaseException) -> BaseException | None:
    """The link in ``exc``'s cause chain proving a file or Hub resource is missing for good.

    Retrying cannot fix a missing Hub repo (gated and disabled included), revision
    or file, a token the Hub rejects (a plain 401), a missing local file, or an
    uncached file under ``HF_HUB_OFFLINE=1``. Anything that can clear by itself
    returns ``None``: a Hub 5xx or rate limit, a timeout, a full disk, a bad
    download, an uncached file while online (the network may be down).

    Only the explicit ``__cause__`` chain is read (lerobot rewraps a Hub error as
    ``raise FileNotFoundError(...) from err``), and only through
    ``FileNotFoundError`` links: an error raised while another was being handled
    (a CUDA OOM in a fallback load) is classified as itself. Cycles end the walk.
    Pure and import-safe: it never raises.

    Args:
        exc: The exception a weights or manifest download raised.

    Returns:
        The link that proves the resource is missing, or ``None``.

    Example:
        >>> missing = FileNotFoundError(2, "No such file", "/opt/w/model.safetensors")
        >>> missing_resource_cause(missing) is missing
        True
        >>> wrapped = FileNotFoundError("config.json not found on the HuggingFace Hub")
        >>> wrapped.__cause__ = TimeoutError("read timed out")
        >>> missing_resource_cause(wrapped) is None
        True
    """
    try:
        from huggingface_hub import constants  # noqa: PLC0415

        try:
            from huggingface_hub import errors as hub  # noqa: PLC0415
        except ImportError:  # reason: before 0.24 the same classes live in .utils
            # reason: the module differs, the class names are the same
            from huggingface_hub import utils as hub  # type: ignore[no-redef]  # noqa: PLC0415

        offline = bool(constants.HF_HUB_OFFLINE)
        # By name: a client the pin allows (0.20) has no DisabledRepoError, and one absent
        # class must not switch the others off.
        gone: tuple[type[BaseException], ...] = tuple(
            cls
            for name in (
                "RepositoryNotFoundError",
                "RevisionNotFoundError",
                "EntryNotFoundError",
                "DisabledRepoError",
            )
            if (cls := getattr(hub, name, None)) is not None
        )
        have_hub = True
    except Exception:  # reason: no Hub client, or one whose import fails (bad HF_HUB_* env)
        have_hub = False
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        if have_hub:
            if isinstance(link, hub.LocalEntryNotFoundError):
                return link if offline else None
            if isinstance(link, gone):
                return link
            if isinstance(link, hub.HfHubHTTPError):
                response = getattr(link, "response", None)
                status = getattr(response, "status_code", None)
                return link if status == _HTTP_UNAUTHORIZED else None
        if not isinstance(link, FileNotFoundError):
            return None
        if link.__cause__ is None:
            return link
        link = link.__cause__
    return None


def missing_resource_error(exc: BaseException, repo_id: str | None = None) -> ROSConfigError | None:
    """``ROSConfigError`` for a download that failed because something is missing, else ``None``.

    ``missing_resource_cause`` decides; the message names what is missing. A gated
    repo gets ``gated_repo_error``'s request-access message (``repo_id``, else the
    repo the Hub response names).

    Args:
        exc: The exception a weights or manifest download raised.
        repo_id: The Hub repo the caller fetched, when it knows it.

    Returns:
        The config error, or ``None`` when the failure may clear by itself.

    Example:
        >>> err = missing_resource_error(FileNotFoundError(2, "No such file", "/opt/w/x"))
        >>> str(err)
        'a file the rSkill needs is missing: /opt/w/x'
    """
    link = missing_resource_cause(exc)
    if link is None:
        return None
    if type(link) is FileNotFoundError:  # a local file; a Hub error is a subclass
        return ROSConfigError(f"a file the rSkill needs is missing: {link.filename or link}")
    response = getattr(link, "response", None)
    if repo_id is None:
        found = _HUB_REPO_IN_URL.search(str(getattr(response, "url", "")))
        repo_id = found.group(1) if found else None
    if repo_id is not None and (gated := gated_repo_error(repo_id, link)) is not None:
        return gated
    status = getattr(response, "status_code", None)
    if status == _HTTP_UNAUTHORIZED and type(link).__name__ == "HfHubHTTPError":
        return ROSConfigError(f"the Hub rejected this machine's token: {link}")
    return ROSConfigError(f"missing on the Hub: {type(link).__name__}: {link}")


def hub_download_error(exc: BaseException, repo_id: str, what: str) -> ROSError:
    """The typed error for a failed Hub download of ``what`` from ``repo_id``.

    Missing for good (``missing_resource_error``) → ``ROSConfigError``; anything
    that may clear by itself → ``ROSRuntimeError``, so a Hub outage never reads
    as a broken skill.

    Args:
        exc: What the download raised.
        repo_id: The Hub repo.
        what: What was downloaded, for the message (``"rskill.yaml"``, ``"snapshot"``).

    Returns:
        The error to raise ``from exc``.

    Example:
        >>> err = hub_download_error(TimeoutError("read timed out"), "OpenRAL/x", "snapshot")
        >>> type(err).__name__, str(err)
        ('ROSRuntimeError', "Failed to download snapshot for 'OpenRAL/x': read timed out")
    """
    missing = missing_resource_error(exc, repo_id)
    if missing is not None:
        return missing
    return ROSRuntimeError(f"Failed to download {what} for '{repo_id}': {exc}")


def load_rskill_manifest(uri: str) -> RSkillManifest:
    """Resolve a bare rSkill reference to a parsed ``RSkillManifest``.

    Accepts a bare name, path, or HF repo id. Resolution order:

    1. **Local file or directory** — ``rskills/smolvla-libero``,
       ``rskills/smolvla-libero/rskill.yaml``, or any absolute path. Tried
       both relative to the current working directory and relative to the
       in-tree OpenRAL repo root.
    2. **HF Hub repo id mapped to local skill** — ``<org>/rskill-<name>`` maps
       to the in-tree manifest whose ``name`` equals the repo id (the in-tree
       root honours ``$OPENRAL_REPO_ROOT``; see ``intree_repo_root``).
    3. **HF Hub repo id** — anything else is treated as a Hub repo and the
       manifest is downloaded via ``huggingface_hub.hf_hub_download``.

    Results are memoised in-process so repeated lookups do not re-hit disk
    or the Hub.

    Args:
        uri: The reference, e.g. ``"rskills/smolvla-libero"`` or
            ``"OpenRAL/rskill-smolvla-franka_panda-libero_spatial"``.

    Returns:
        The parsed and validated ``RSkillManifest``.

    Raises:
        ROSConfigError: If the reference is neither a local path nor a Hub repo id,
            the Hub has no such repo, revision or ``rskill.yaml`` (or it is gated),
            or the manifest fails validation.
        ROSRuntimeError: The Hub could not be reached or failed (a 5xx, a timeout):
            it may clear by itself (``hub_download_error``).
    """
    if uri in _RSKILL_MANIFEST_CACHE:
        return _RSKILL_MANIFEST_CACHE[uri]

    yaml_path: Path | None = None
    for candidate in _candidate_local_paths(uri):
        if candidate.is_file() and candidate.suffix in (".yaml", ".yml"):
            yaml_path = candidate
            break
        if candidate.is_dir() and (candidate / "rskill.yaml").is_file():
            yaml_path = candidate / "rskill.yaml"
            break

    if yaml_path is not None:
        manifest = parse_rskill_manifest(yaml_path, source=uri)
        _RSKILL_MANIFEST_CACHE[uri] = manifest
        return manifest

    # An HF Hub repo id whose rSkill ships in-tree (``OpenRAL/rskill-smolvla-franka_panda-
    # libero_spatial-bf16`` lives in ``rskills/smolvla-libero``) resolves to that manifest
    # by its ``name``: the in-tree copy wins over a possibly older published one, without
    # a network call. Logged (DEBUG: CLI commands print JSON on stdout, where structlog's
    # stock renderer also writes), since it changes which config a Hub id runs with.
    if "/" in uri:
        intree_path = _intree_manifest_path_by_name(uri)
        if intree_path is not None:
            log.debug("rskill.manifest_resolved_in_tree", uri=uri, path=str(intree_path))
            manifest = parse_rskill_manifest(intree_path, source=uri)
            _RSKILL_MANIFEST_CACHE[uri] = manifest
            return manifest

    # Fall through to HF Hub.
    try:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415
    except ImportError as exc:
        raise ROSConfigError(
            f"rSkill {uri!r} is not a local path and 'huggingface_hub' is not "
            "installed; cannot resolve. Install with: "
            "uv add huggingface_hub --package openral-rskill"
        ) from exc

    try:
        manifest_path = hf_hub_download(
            repo_id=uri,
            filename="rskill.yaml",
            cache_dir=str(_CACHE_HOME),
        )
    except Exception as exc:  # reason: typed by hub_download_error
        # HFValidationError: not a repo id either (a mistyped path). A Hub error that is
        # also a ValueError (BadRequestError; LocalEntryNotFoundError before hub 1.0) is
        # an OSError, and typed below.
        if isinstance(exc, ValueError) and not isinstance(exc, OSError):
            raise ROSConfigError(
                f"failed to resolve rSkill reference {uri!r}: not a local path "
                f"and not a Hub repo id: {exc}"
            ) from exc
        # Missing for good (repo, revision, file, gated) → ROSConfigError; an outage → a
        # ROSRuntimeError, so the skill is not reported broken while the Hub is down.
        raise hub_download_error(exc, uri, "rskill.yaml") from exc

    manifest = parse_rskill_manifest(manifest_path, source=uri)
    _RSKILL_MANIFEST_CACHE[uri] = manifest
    return manifest


def resolve_rskill_to_hf(uri: str) -> str:
    """Resolve a bare rSkill reference to a HF Hub repo id or local path.

    Looks up the manifest via ``load_rskill_manifest`` and returns
    either the bare HF Hub repo id (when ``weights_uri`` is ``hf://...``)
    or an absolute local filesystem path (when ``weights_uri`` is
    ``local://...``). Both forms are accepted by ``from_pretrained``
    helpers like ``lerobot.policies.pi05.PI05Policy.from_pretrained``,
    so callers can pass the result through unchanged.

    The ``local://`` form is the bridge for one-shot artifacts that
    haven't been (or can't be) pushed to the Hub -- e.g. the locally
    converted ``robocasa/robocasa365_checkpoints/pi05_pretrain_human300``
    orbax->lerobot output under
    ``outputs/run_artifacts/r365_pi05_ckpt_lerobot/``. Paths are
    resolved relative to the current working directory at load time;
    absolute paths in the manifest are honoured verbatim.

    Args:
        uri: A bare rSkill reference — same shapes as ``load_rskill_manifest``.

    Returns:
        Bare HF Hub repo id (e.g. ``"lerobot/smolvla_libero"``) or an
        absolute filesystem path string.

    Raises:
        ROSConfigError: If the manifest cannot be resolved, the
            ``weights_uri`` scheme is neither ``hf://`` nor ``local://``,
            or a ``local://`` target doesn't exist on disk.
    """
    target, _ = resolve_rskill_to_hf_with_revision(uri)
    return target


def bundled_weights_dir(uri: str) -> Path | None:
    """The directory ``uri`` names when it holds the skill's weights itself, else ``None``.

    This is the shape ``rSkill.from_pretrained`` leaves behind: a snapshot carrying
    ``rskill.yaml`` next to ``model.safetensors`` (or, for a sharded checkpoint,
    ``model.safetensors.index.json`` + its shards). Following its manifest's ``hf://``
    pointer from there sends every adapter back to the Hub for a repo that was just
    downloaded: online that is a second 8 GB fetch into the default HF cache, offline it is
    a hard failure, because ``openral rskill install`` never writes to that cache. In-tree
    ``rskills/<name>/`` directories ship no weights, so they follow their ``weights_uri``.

    A bundled torch checkpoint (``*.pt`` / ``*.pth`` / ``*.ckpt``, e.g. Cosmos Policy)
    counts too. Bare ``*.safetensors`` does not: in-tree rSkills ship processor
    ``*.safetensors`` files and must keep following their ``weights_uri``.

    Example:
        >>> bundled_weights_dir("OpenRAL/rskill-smolvla-franka_panda-libero_spatial") is None
        True
    """
    snapshot = Path(uri)
    if snapshot.is_dir() and (
        any(
            (snapshot / name).is_file()
            for name in ("model.safetensors", "model.safetensors.index.json")
        )
        or any(p.suffix in {".pt", ".pth", ".ckpt"} for p in snapshot.iterdir() if p.is_file())
    ):
        return snapshot
    return None


def resolve_rskill_to_hf_with_revision(uri: str) -> tuple[str, str | None]:
    """Resolve a bare rSkill reference to ``(repo_id_or_path, revision)``.

    Same resolution as ``resolve_rskill_to_hf``, but splits the optional
    ``@<branch-or-sha>`` revision pin off an ``hf://`` ``weights_uri`` and
    returns it separately. HF ``from_pretrained`` / ``snapshot_download`` treat
    their repo-id argument as a bare id and ignore an appended ``@<sha>``, so the
    pin must be passed via the ``revision`` kwarg or it is silently dropped
    (security audit 2026-06, finding H4). ``local://`` targets have no revision.

    Args:
        uri: A bare rSkill reference (name, path, or HF repo id).

    Returns:
        ``(repo_id, revision)`` for ``hf://`` weights (``revision`` is ``None``
        when unpinned), or ``(absolute_path, None)`` for ``local://`` weights.

    Raises:
        ROSConfigError: If the manifest cannot be resolved, has no
            ``weights_uri``, the scheme is unsupported, a ``local://`` target
            doesn't exist, or ``OPENRAL_REQUIRE_SIGNED_SKILLS=1`` is set.
        ROSRuntimeError: The Hub failed while fetching the manifest
            (``load_rskill_manifest``).
    """
    manifest = load_rskill_manifest(uri)
    # Every policy adapter (sim, ``behavior serve``) resolves its weights here
    # without going through ``rSkill.from_pretrained``, so the provenance guard
    # runs here too — on every call, cached manifest or not.
    rSkill._check_provenance(manifest, source=uri)
    snapshot = bundled_weights_dir(uri)
    if snapshot is not None:
        return str(snapshot.resolve()), None
    weights = manifest.weights_uri
    if weights is None:
        raise ROSConfigError(
            f"rSkill {manifest.name!r} has no weights_uri to resolve; only "
            "weights-bearing skills (vla/policy kinds) can be resolved to a HF "
            "Hub repo id or local path."
        )
    if weights.startswith("hf://"):
        repo_id, _, revision = weights[len("hf://") :].partition("@")
        return repo_id, (revision or None)
    if weights.startswith("local://"):
        raw = weights[len("local://") :]
        path = Path(raw)
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if not path.exists():
            raise ROSConfigError(
                f"rSkill {manifest.name!r} weights_uri={weights!r} resolves to "
                f"{path!s} but that path does not exist"
            )
        return str(path), None
    raise ROSConfigError(
        f"rSkill {manifest.name!r} weights_uri is {weights!r}; "
        "only hf:// and local:// schemes are supported in a skill manifest's weights_uri"
    )
