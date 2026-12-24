"""Scaffolder for new rSkill packages — backs ``ral skill new``.

Copies ``rskills/template/`` to a target directory and rewrites a small,
fixed set of placeholders (manifest ``name`` / ``license`` /
``embodiment_tags``), then re-validates the result through
`RSkillManifest.from_yaml` and `rSkill.from_yaml` so any
malformed scaffold fails at scaffold-time rather than lazily on first
load.

Used by:

- ``ral skill new <id>`` (Typer command in ``openral_cli.main``).
- ``tools/rskill_scaffolder.py`` (standalone argparse wrapper).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import structlog
import yaml
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import (
    CANONICAL_MODEL_TOKENS,
    EmbodimentTag,
    RSkillLicensePosture,
    RSkillManifest,
    expected_repo_name,
)
from openral_rskill.loader import rSkill

from openral_cli._rskill_intel import RSkillFamily, RSkillPatch, family_defaults

log = structlog.get_logger(__name__)

_TEMPLATE_DIR_NAME = "template"
_MANIFEST_FILENAME = "rskill.yaml"
_README_FILENAME = "README.md"


def _default_template_dir() -> Path:
    """Resolve the in-tree ``rskills/template/`` directory.

    Walks upward from this file's location until it finds a ``rskills/``
    sibling, then returns ``rskills/template``. This makes the helper
    work both when invoked from inside the installed CLI wheel and when
    invoked via ``tools/rskill_scaffolder.py`` against an editable
    workspace.
    """
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "rskills" / _TEMPLATE_DIR_NAME
        if candidate.is_dir():
            return candidate
    raise ROSConfigError(
        "Could not locate rskills/template/ relative to "
        f"{Path(__file__).resolve()}; pass template_dir= explicitly."
    )


def scaffold_rskill(
    rskill_id: str,
    *,
    out_dir: Path,
    owner: str,
    license_: RSkillLicensePosture,
    embodiment_tag: EmbodimentTag,
    family: RSkillFamily | None = None,
    patch: RSkillPatch | None = None,
    template_dir: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Scaffold a new local rSkill package from ``rskills/template/``.

    Args:
        rskill_id: Local skill id, convention ``<policy>-<task>`` (e.g.
            ``pi05-pick-cube``). Names the directory; the manifest ``name``
            is the canonical ``<owner>/rskill-<model>-<robot>-<task>`` built
            from it, the model family and ``embodiment_tag``
            (``rskill-pi05-franka_panda-pick_cube``). It must name a task: the
            part left after the model and the robot.
        out_dir: Destination directory. The scaffold lands here directly
            (no extra ``rskill_id`` segment is appended).
        owner: HF Hub owner segment for the manifest ``name`` field
            (e.g. ``"your-org"``).
        license_: License posture to write into the manifest.
        embodiment_tag: Canonical embodiment tag to declare in
            ``embodiment_tags``.
        family: Optional ``RSkillFamily``. When set,
            `openral_cli._rskill_intel.family_defaults` provides
            the manifest baseline (``model_family``, ``chunk_size``,
            ``quantization``, latency budget, …) so a fresh ACT scaffold
            doesn't ship pi0.5 numbers. ``None`` leaves the template
            (currently pi0.5-shaped) as the baseline.
        patch: Optional manifest patch to overlay on top of the family
            defaults — typically built by
            `openral_cli._rskill_intel.introspect_hf` from a
            checkpoint's ``config.json``. Wins over both ``family``
            defaults and template values, but loses to the rename /
            license rewrite.
        template_dir: Override the in-tree template location. Defaults
            to ``rskills/template/`` relative to this file.
        overwrite: If ``True``, an existing ``out_dir`` is replaced
            once the new scaffold is valid. If ``False`` (default), a pre-existing
            ``out_dir`` raises `ROSConfigError`.

    Returns:
        The resolved ``out_dir`` path.

    Raises:
        ROSConfigError: ``out_dir`` already exists and ``overwrite`` is
            ``False``; or the template directory cannot be located; or
            ``rskill_id`` names no task or one a Hub name cannot carry; or
            the generated manifest fails Pydantic / loader validation
            (an existing ``out_dir`` is then left as it was).

    Example:
        >>> # from openral_cli._rskill_scaffolder import scaffold_rskill
        >>> # scaffold_rskill(
        >>> #     "pi05-pick-cube",
        >>> #     out_dir=Path("rskills/pi05-pick-cube"),
        >>> #     owner="your-org",
        >>> #     license_=RSkillLicensePosture.APACHE_2_0,
        >>> #     embodiment_tag="franka_panda",
        >>> # )
    """
    resolved_out = out_dir.resolve()
    src = (template_dir or _default_template_dir()).resolve()

    if not (src / _MANIFEST_FILENAME).is_file():
        raise ROSConfigError(f"template directory {src} is missing {_MANIFEST_FILENAME}")

    if resolved_out.exists():
        if not overwrite:
            raise ROSConfigError(
                f"refusing to overwrite existing path {resolved_out}; "
                "pass overwrite=True (or --overwrite on the CLI) to replace it."
            )
        if not resolved_out.is_dir():
            raise ROSConfigError(f"refusing to overwrite {resolved_out}: it is not a directory")

    # Built and validated beside ``out_dir``, which is touched only once nothing can be
    # refused any more.
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scaffold-", dir=resolved_out.parent) as staging:
        built = Path(staging) / "new" / resolved_out.name
        shutil.copytree(src, built)
        name = _rewrite_manifest(
            built / _MANIFEST_FILENAME,
            rskill_id=rskill_id,
            owner=owner,
            license_=license_,
            embodiment_tag=embodiment_tag,
            family=family,
            patch=patch,
        )
        _rewrite_readme(
            built / _README_FILENAME,
            rskill_id=rskill_id,
            owner=owner,
            name=name,
        )
        _validate_scaffold(built, resolved_out)
        # Outside ``staging``, which is deleted on every way out.
        replaced = resolved_out.with_name(f"{Path(staging).name}-replaced")
        try:
            if resolved_out.exists():
                resolved_out.rename(replaced)
            built.rename(resolved_out)
        except BaseException:  # reason: also Ctrl-C, which would lose the old package
            if replaced.exists():
                if resolved_out.exists():
                    log.error("rskill_scaffolder.previous_kept", path=str(replaced))
                else:
                    replaced.rename(resolved_out)
            raise
        if replaced.exists():
            shutil.rmtree(replaced)

    log.info(
        "rskill_scaffolder.created",
        rskill_id=rskill_id,
        out_dir=str(resolved_out),
        owner=owner,
        license=license_.value,
        embodiment_tag=embodiment_tag,
        family=family,
        from_hf=(patch or {}).get("weights_uri"),
    )
    return resolved_out


def _rewrite_manifest(
    manifest_path: Path,
    *,
    rskill_id: str,
    owner: str,
    license_: RSkillLicensePosture,
    embodiment_tag: EmbodimentTag,
    family: RSkillFamily | None,
    patch: RSkillPatch | None,
) -> str:
    """Rewrite the scaffolded fields in ``rskill.yaml`` in place; return the ``name``.

    Application order (lowest → highest precedence):

    1. The on-disk template values (currently a pi0.5-shaped baseline).
    2. Family-aware defaults from
       `openral_cli._rskill_intel.family_defaults` when
       ``family`` is set — overrides ``model_family`` /
       ``chunk_size`` / ``quantization`` / latency budget / etc.
    3. The explicit ``patch`` (typically from ``--from-hf``
       introspection) — overrides family defaults with checkpoint-side
       facts (real chunk_size, real image-feature names, real state dim).
    4. CLI-driven rename / license rewrite — always authoritative.

    Round-trips through ``yaml.safe_load`` → mutate → ``yaml.safe_dump``
    so inline template comments are stripped (documented in the
    template header).
    """
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ROSConfigError(f"template manifest {manifest_path} did not parse as a mapping")

    # Layer (2): family defaults.
    if family is not None:
        _apply_patch(raw, dict(family_defaults(family)))

    # Layer (3): introspection patch.
    if patch:
        _apply_patch(raw, dict(patch))

    # Layer (4): the always-authoritative CLI rewrite. Re-apply *after*
    # the patch so a stale ``weights_uri`` left in the patch (e.g.
    # placeholder template URL) never wins.
    raw["name"] = f"{owner}/rskill-{rskill_id}"
    raw["license"] = license_.value
    raw["embodiment_tags"] = [embodiment_tag]
    if not raw.get("weights_uri", "").startswith("hf://") or "TEMPLATE" in str(raw["weights_uri"]):
        raw["weights_uri"] = f"hf://{owner}/{rskill_id}"
    if "source_repo" in raw and (
        not str(raw["source_repo"]).startswith("hf://") or "TEMPLATE" in str(raw["source_repo"])
    ):
        raw["source_repo"] = f"hf://{owner}/{rskill_id}"
    processors = raw.get("processors")
    if isinstance(processors, dict):
        for field in ("preprocessor_uri", "postprocessor_uri"):
            if "TEMPLATE" in str(processors.get(field)):
                filename = str(processors[field]).rsplit("/", 1)[1]
                processors[field] = f"{raw['weights_uri']}/{filename}"
    name = _canonical_name(raw, rskill_id=rskill_id, owner=owner, embodiment_tag=embodiment_tag)
    raw["name"] = name

    manifest_path.write_text(
        yaml.safe_dump(raw, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    return name


def _canonical_name(
    raw: dict[str, object], *, rskill_id: str, owner: str, embodiment_tag: str
) -> str:
    """The Hub name for ``rskill_id``, whose ``<task>`` is always the id's own.

    ``expected_repo_name`` falls back to the manifest's first scene when a name has no
    usable task, so ``pi05`` and ``pi05-pick.cube`` would share one Hub repo.

    Raises:
        ROSConfigError: ``rskill_id`` names no task, or one a Hub name cannot carry.
    """
    suggested = expected_repo_name(RSkillManifest.model_validate(raw))
    _, model, robot, _ = suggested.split("/", 1)[1].split("-")
    slug = rskill_id.lower().replace("-", "_")
    named = [t for t in CANONICAL_MODEL_TOKENS if slug == t or slug.startswith(f"{t}_")]
    if named and model not in named:
        log.warning(
            "rskill_scaffolder.id_names_another_model",
            rskill_id=rskill_id,
            id_model=max(named, key=len),
            manifest_model=model,
            hint="pass --family (or --from-hf) if the id is right",
        )
    # The full tag before its short robot token: so101_follower is not robot so101 + a task.
    for prefixes in ((model,), (embodiment_tag.lower().replace("-", "_"), robot)):
        for prefix in prefixes:
            if slug == prefix or slug.startswith(f"{prefix}_"):
                slug = slug[len(prefix) :].strip("_")
                break
    name = f"{owner}/rskill-{model}-{robot}-{slug}"
    if slug:
        raw["name"] = name
        name = expected_repo_name(RSkillManifest.model_validate(raw))
    task = name.rsplit("-", 1)[1]
    # A trailing dtype is dropped on purpose: an rSkill id carries none.
    if not slug or not (slug == task or slug.startswith(f"{task}_")):
        raise ROSConfigError(
            f"rSkill id {rskill_id!r} names no task to build its Hub name from. Use "
            f"<model>-<task> with letters, digits, '-' and '_', e.g. {model}-pick-cube "
            f"(→ {owner}/rskill-{model}-{robot}-pick_cube)."
        )
    return name


def _apply_patch(raw: dict[str, object], patch: dict[str, object]) -> None:
    """Overlay ``patch`` keys onto ``raw``, dropping keys explicitly set to ``None``.

    Setting a manifest key to ``None`` in a patch means "remove this
    optional block from the template" (e.g. the ACT family clears
    ``min_vram_gb`` / ``n_action_steps`` since neither applies). Any
    other value (including empty dicts / lists) overwrites in place.
    """
    for key, value in patch.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value


def _rewrite_readme(readme_path: Path, *, rskill_id: str, owner: str, name: str) -> None:
    """Replace ``TEMPLATE_ORG`` / ``TEMPLATE_ID`` sentinels in the README."""
    if not readme_path.is_file():
        return
    text = readme_path.read_text(encoding="utf-8")
    text = text.replace("TEMPLATE_ORG/rskill-TEMPLATE_ID", name)
    text = text.replace("rskill-TEMPLATE_ID", name.split("/", 1)[1])
    text = text.replace("TEMPLATE_ORG", owner)
    text = text.replace("TEMPLATE_ID", rskill_id)
    readme_path.write_text(text, encoding="utf-8")


def _validate_scaffold(scaffold_dir: Path, out_dir: Path) -> None:
    """Re-validate the generated manifest through the full loader path.

    Errors and warnings name ``out_dir``, where the package will be.
    """
    manifest_path = scaffold_dir / _MANIFEST_FILENAME
    # Pydantic-level validation first — gives the cleanest error message
    # when the rewrite produced an invalid YAML shape.
    RSkillManifest.from_yaml(str(manifest_path))
    # Full rSkill loader path — walks eval/*.json. No weights are loaded, so a
    # non-commercial license needs no acknowledgement to be written down.
    # An empty eval/ directory is OK (loader's _validate_eval_jsons
    # early-returns on an empty glob).
    rSkill.from_yaml(manifest_path, commercial_use=False, source=str(out_dir / _MANIFEST_FILENAME))
