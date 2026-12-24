"""Shared HF Hub publishing helpers — token resolution, scope check, ignore patterns.

Lifted from ``tools.rskill_publisher`` so ``openral dataset push`` and the
skill publisher share one path for token discovery, scope verification, and
ignore-pattern filtering (CLAUDE.md §1.13).

* ``resolve_token`` — explicit token arg, else ``HF_TOKEN`` /
  ``HUGGINGFACE_HUB_TOKEN`` env vars; raises
  ``openral_core.exceptions.ROSConfigError`` with a hint when none found.
* ``ensure_private`` — re-fetches repo metadata after creation and aborts
  if the API reports it public (``create_repo(private=True)`` does not flip
  an existing public repo).
* ``IGNORE_PATTERNS`` — same secrets / build-artifact glob as
  ``rskill_publisher``.
* ``license_files`` — the terms and notice a repo must carry for its weights' license.
* ``head_commit`` — the commit an upload builds on, so nobody else's change is overwritten.
* ``published_file`` — what a repo already has under a name, so a republish keeps it.
* ``refuse_device_bound_artifacts`` — refuses a folder holding a TensorRT engine
  (ADR-0139: an engine is compiled for one GPU and TensorRT version, so it is
  built on the target from ONNX, never published).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Final

import structlog
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import RSkillLicensePosture

if TYPE_CHECKING:
    from huggingface_hub import HfApi

__all__ = [
    "DEVICE_BOUND_SUFFIXES",
    "IGNORE_PATTERNS",
    "ensure_private",
    "head_commit",
    "license_files",
    "published_file",
    "refuse_device_bound_artifacts",
    "resolve_token",
]

log = structlog.get_logger(__name__)

# Artifacts compiled for one device: never uploaded to the Hub (ADR-0139).
DEVICE_BOUND_SUFFIXES: Final[frozenset[str]] = frozenset({".engine", ".plan", ".trt"})

# Files / directories excluded from every HF Hub upload. Same set the
# rSkill publisher uses — keeps secrets out of public-by-accident repos.
IGNORE_PATTERNS: Final[list[str]] = [
    "*.pyc",
    "__pycache__",
    ".env",
    ".env.*",
    "*.key",
    "*.pem",
    ".DS_Store",
    "Thumbs.db",
]


#: What section 3.1 of the Gemma terms requires in the "Notice" file, word for word: the
#: original wording, or the one of the terms as modified on April 1, 2026.
_GEMMA_NOTICES: Final[tuple[str, ...]] = tuple(
    f"Gemma is provided under and subject to the Gemma Terms of Use found at {url}"
    for url in ("ai.google.dev/gemma/terms", "gemma.ai/resources/terms")
)


def head_commit(api: HfApi, repo_id: str) -> str | None:
    """The newest commit of a model repo on the Hub, or ``None`` when the repo does not exist.

    Read what a publish keeps at this commit (``published_file``) and give it to the upload as
    ``parent_commit``: the Hub then refuses the upload if the repo changed in between.
    """
    from huggingface_hub.errors import (  # noqa: PLC0415  # reason: optional at import
        RepositoryNotFoundError,
    )

    try:
        return api.model_info(repo_id).sha
    except RepositoryNotFoundError:
        return None


def commit_on_head(
    api: HfApi, repo_id: str, commit: Callable[[str | None], object], *, attempts: int = 3
) -> None:
    """Call ``commit`` with the repo's newest commit, to be used as ``parent_commit``.

    When someone else pushed in between, the Hub refuses that commit. ``commit`` is then called
    again with the new parent and has to read again what it keeps of the repo: the notice that
    was there before may be gone, or another one may be there.

    Args:
        api: The client that reads the newest commit.
        repo_id: The model repo.
        commit: Reads what it needs at the parent it gets, and uploads on top of it.
        attempts: How often it is called at most.

    Raises:
        HfHubHTTPError: Any other refusal, or the repo changed during every attempt.
    """
    from huggingface_hub.errors import HfHubHTTPError  # noqa: PLC0415  # reason: optional at import

    for attempt in range(1, attempts + 1):
        try:
            commit(head_commit(api, repo_id))
            return
        except HfHubHTTPError as exc:
            conflict = exc.response is not None and exc.response.status_code in (409, 412)
            if not conflict or attempt == attempts:
                raise
            log.warning("hf_publish.repo_changed_meanwhile", repo_id=repo_id, attempt=attempt)


def published_file(
    api: HfApi, repo_id: str, name: str, revision: str | None = None
) -> bytes | None:
    """The content of ``name`` in a model repo on the Hub, or ``None`` when it has no such file.

    A Hub that cannot be asked raises: a file that may exist must not be replaced. The cache
    is not read: ``hf_hub_download`` answers from it, however old, when the Hub fails.
    """
    from huggingface_hub.errors import (  # noqa: PLC0415  # reason: optional at import
        EntryNotFoundError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
    )

    try:
        with TemporaryDirectory() as empty_cache:
            file = api.hf_hub_download(repo_id, name, revision=revision, cache_dir=empty_cache)
            return Path(file).read_bytes()
    except LocalEntryNotFoundError:  # an ``EntryNotFoundError`` too, but it means unreachable
        raise
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None


def license_files(
    license_id: str,
    folder: Path | None = None,
    published: Callable[[str], bytes | None] = lambda name: None,
) -> dict[str, bytes]:
    """Files a Hub repo must carry because of its weights' license: ``{file name: content}``.

    The Gemma Terms of Use (section 3.1) require a copy of the terms, a "Notice" text file
    and the use restrictions with every distribution. Every other license returns ``{}``;
    for ``llama2`` a warning says which files the publisher must add by hand.

    Args:
        license_id: An ``RSkillLicensePosture`` value or a Hub card's ``license``.
        folder: The folder about to be uploaded. A file it already has is the author's and is
            left out, except a ``Notice.txt`` without the sentence the terms require: that
            one is returned with our notice added below the author's text.
        published: What the Hub repo already has under a name (``published_file``), or ``None``.
            It counts as the author's where ``folder`` has no such file, so a republish keeps it.

    Example:
        >>> sorted(license_files("gemma"))
        ['LICENSE_GEMMA.txt', 'Notice.txt']
        >>> license_files("apache-2.0")
        {}
    """
    if license_id == RSkillLicensePosture.LLAMA_2.value:
        log.warning(
            "hf_publish.license_files_needed",
            license=license_id,
            hint="The Llama 2 Community License must go out with the weights: add a copy of it "
            "and a Notice text file with Meta's attribution notice (section 1.b).",
        )
    if license_id != RSkillLicensePosture.GEMMA.value:
        return {}
    ours = Path(__file__).parent / "licenses"
    files = {name: (ours / name).read_bytes() for name in ("LICENSE_GEMMA.txt", "Notice.txt")}
    for name in list(files):
        own = folder / name if folder is not None else None
        text = own.read_bytes() if own is not None and own.exists() else published(name)
        if text is None:
            continue
        words = " ".join(text.decode("utf-8", "replace").split())
        if name != "Notice.txt" or any(notice in words for notice in _GEMMA_NOTICES):
            del files[name]
        else:
            log.warning("hf_publish.notice_completed", file=name, license=license_id)
            files[name] = text.rstrip() + b"\n\n" + files[name]
    return files


def refuse_device_bound_artifacts(folder: Path) -> None:
    """Refuse to publish ``folder`` when it holds a device-compiled artifact.

    A TensorRT engine (``*.engine`` / ``*.plan`` / ``*.trt``) runs only on the GPU
    architecture and TensorRT version it was built with, so a downloaded one is
    useless on most targets. Publish the ONNX graph instead; the target builds
    its own engine (ADR-0139).

    Args:
        folder: The folder about to be uploaded.

    Raises:
        ROSConfigError: One or more device-compiled files are present.

    Example:
        >>> import tempfile
        >>> refuse_device_bound_artifacts(Path(tempfile.mkdtemp()))  # nothing to refuse
    """
    found = sorted(
        str(p.relative_to(folder))
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in DEVICE_BOUND_SUFFIXES
    )
    if found:
        raise ROSConfigError(
            f"{folder}: refusing to publish device-compiled artifacts {found}. A TensorRT engine "
            "is compiled for one GPU and TensorRT version; publish the ONNX graph and build the "
            "engine on the target (ADR-0139)."
        )


def resolve_token(token_arg: str | None = None) -> str:
    """Return the HF token from the argument or the environment.

    Args:
        token_arg: Value passed via a ``--token`` CLI flag (may be None).
            When provided, takes precedence over the environment.

    Returns:
        The resolved token string.

    Raises:
        ROSConfigError: When no token is available (with a hint listing
            the env vars and the CLI flag).

    Example:
        >>> import os
        >>> os.environ["HF_TOKEN"] = "hf_test_token"
        >>> resolve_token()
        'hf_test_token'
        >>> resolve_token("hf_override")
        'hf_override'
        >>> del os.environ["HF_TOKEN"]
    """
    token = token_arg or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        raise ROSConfigError(
            "no HF token found; set HF_TOKEN (or HUGGINGFACE_HUB_TOKEN) env var, "
            "or pass --token <hf_xxx>. Token must have 'repo.write' scope. "
            "Generate at https://huggingface.co/settings/tokens."
        )
    return token


def ensure_private(api: HfApi, repo_id: str, *, repo_type: str = "model") -> None:
    """Re-fetch repo metadata and raise if it is not private.

    Critical safety gate: even when ``create_repo`` was called with
    ``private=True``, an existing public repo at the same id will NOT
    be auto-flipped to private. This function verifies the live state
    on the Hub.

    Args:
        api: Authenticated ``huggingface_hub.HfApi`` client.
        repo_id: The repository to verify (e.g. ``"openral/dataset-foo"``).
        repo_type: ``"model"`` (default — used by rSkills), ``"dataset"``
            (used by dataset uploads), or ``"space"``.

    Raises:
        ROSConfigError: When the repo is not private or metadata cannot
            be fetched. The caller must abort the upload and let the user
            either delete the existing public repo or rename.
    """
    # HF Hub returns different concrete info types per repo_type, but all
    # carry the .private attribute. Use Any to side-step the union plumbing.
    info: Any
    try:
        if repo_type == "dataset":
            info = api.dataset_info(repo_id)
        elif repo_type == "space":
            info = api.space_info(repo_id)
        else:
            info = api.model_info(repo_id)
    except Exception as exc:  # HF SDK raises many specific types
        raise ROSConfigError(f"privacy check failed for {repo_type} '{repo_id}': {exc!s}") from exc

    if not info.private:
        raise ROSConfigError(
            f"ABORT: {repo_type} '{repo_id}' is public on the HF Hub. "
            "OpenRAL never publishes a public repo automatically. "
            "Delete the existing public repo manually before retrying."
        )
