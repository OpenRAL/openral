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
* ``publishable_files`` — what of a folder goes to the Hub and what is left out (secrets,
  environments, version control, caches), for all three upload paths; refuses a link that
  would publish a file from outside the folder, and a file that may hold a secret.
* ``left_out_note`` — the left-out names, and the files not searched, for the user.
* ``only_these_files`` — hands ``HfApi.upload_folder`` the checked files and no others.
* ``license_files`` — the terms and notice a repo must carry for its weights' license.
* ``head_commit`` — the commit an upload builds on, so nobody else's change is overwritten.
* ``published_file`` — what a repo already has under a name, so a republish keeps it.
* ``refuse_device_bound_artifacts`` — refuses a folder holding a TensorRT engine
  (ADR-0139: an engine is compiled for one GPU and TensorRT version, so it is
  built on the target from ONNX, never published).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from fnmatch import fnmatchcase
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
    "ensure_private",
    "head_commit",
    "is_private",
    "left_out_note",
    "license_files",
    "only_these_files",
    "publishable_files",
    "published_file",
    "refuse_device_bound_artifacts",
    "resolve_token",
]

log = structlog.get_logger(__name__)

# Artifacts compiled for one device: never uploaded to the Hub (ADR-0139).
DEVICE_BOUND_SUFFIXES: Final[frozenset[str]] = frozenset({".engine", ".plan", ".trt"})

# Names that are secrets or clutter for certain: left out, and listed. Compared at any depth, in
# lower case, with "_" for "-"; a backup or an editor's copy counts as the file itself.
_PRIVATE_NAMES: Final[tuple[str, ...]] = (
    *(".env", ".env.*", ".env_*", ".envrc", ".secret", ".secrets", ".secrets.*", ".netrc"),
    *("_netrc", ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".dockercfg", ".config"),
    *(".pypirc", ".npmrc", ".pgpass", ".htpasswd", ".s3cfg", ".boto", ".*_history"),
    *(".git", ".svn", ".hg", ".venv", "venv", ".tox", ".nox", "node_modules", "__pycache__"),
    *(".cache", ".mypy_cache", ".pytest_cache", ".ruff_cache", "wandb", ".ipynb_checkpoints"),
    *(".idea", ".vscode", ".ds_store", "thumbs.db"),
)
# Of files only: "observation.images.env" is a camera's folder. "token" and "stored_tokens" are
# where huggingface_hub saves a login.
_PRIVATE_FILES: Final[tuple[str, ...]] = (
    *("*.env", "*.env.local", "*.key", "*.pem", "*.p8", "*.p12", "*.pfx", "*.jks", "*.keystore"),
    *("*.ppk", "*.kdbx", "*.der", "*.gpg", "*.key.txt", "*.pem.txt", "*.tfstate", "*.pyc"),
    *("id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", ".git_credentials*", "kaggle.json"),
    *("credentials", ".credentials", "credentials.json", "application_default_credentials.json"),
    *("service_account*.json", "token", ".token", "*.token", "hf_token", ".hf_token"),
    *("stored_tokens",),
)
# What a backup or a copy adds to a name: "Copy of x", "x (1)", "x (copy)"; at the end ".bak",
# "-old" and the like; and "_old", " - Copy" before the suffix.
_COPY_MARK: Final = re.compile(r"^(copy[-_\s]of[-_\s])+|\s*\((\d+|copy)\)")
_BACKUP_ENDING: Final = re.compile(
    r"(~|#|[-_\s]+(bak|backup|old|orig|copy)|\s"
    r"|\.(bak|backup|old|orig|save|copy|tmp|sw[a-p]|\d+))++$"
)
_BACKUP_BEFORE_SUFFIX: Final = re.compile(r"([-_\s]+(bak|backup|old|orig|copy))+(?=\.[^.]+$)")

# Words that make the name of a small text-like file doubtful: the upload is refused, so that
# neither a secret goes up nor a file of the package is lost unseen.
_DOUBTFUL_SUFFIXES: Final[frozenset[str]] = frozenset(
    ("", ".txt", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".csv", ".log")
)
_SECRET_WORD: Final = re.compile(
    r"passw(or)?d|(api|access|secret|private)_?keys?(?![a-z])"
    r"|(?<![a-z])(secret|credential)s?(?![a-z])"
    r"|(?<![a-z])(auth|oauth|access|refresh|bearer|session|api|hf)_tokens?(?![a-z])"
)
_TOKEN_WORD: Final = re.compile(r"(?<![a-z])tokens?(?![a-z])|(^|\.)env\.txt$")
# A tokenizer's own tables, and a model's data.
_TOKEN_TABLE: Final = re.compile(
    r"(?<![a-z])((bpe|special|added|extra|stop|vocab|image|video|action|mask|pad|bos|eos|unk|num|max)"
    r"_tokens?|tokens?_?(to|2)_?ids?|ids?_?(to|2)_?tokens?|tokens?_(ids?|map|list|types?|counts?)"
    r"|^tokens(?=\.(txt|json)$))(?![a-z])"
)
_CAMEL_CASE: Final = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# Secrets that a file with an ordinary name can hold: the kind, how it starts (one of these is in
# the text, or the slower pattern is not tried), and its form. The groups hold the random part.
# Its length is bounded, so a file full of beginnings is not read to the end from each of them.
_SECRET_TEXT: Final[tuple[tuple[str, tuple[bytes, ...], re.Pattern[bytes]], ...]] = (
    (
        "a private key",
        (b"PRIVATE KEY",),
        re.compile(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"),
    ),
    # Not a commit or a SHA-256 after a name that ends in "hf_".
    (
        "a Hugging Face token",
        (b"hf_", b"api_org_"),
        re.compile(
            rb"(?:hf|api_org)_(?:(?:oauth|jwt)_([\w.-]{30,200})"
            rb"|(?!(?:[0-9a-f]{40}|[0-9a-f]{64})(?![A-Za-z0-9]))([A-Za-z0-9]{30,200}))"
        ),
    ),
    (
        "an AWS access key",
        (b"AKIA", b"ASIA"),
        re.compile(rb"(?:AKIA|ASIA)([A-Z0-9]{16})(?![A-Za-z0-9])"),
    ),
    (
        "a GitHub token",
        (b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_", b"github_pat_"),
        re.compile(rb"(?:gh[pousr]|github_pat)_(\w{36,200})"),
    ),
    # Anthropic, OpenRouter, OpenAI (new and old form)
    (
        "an API key",
        (b"sk-",),
        re.compile(
            rb"sk-(?:(?:ant|or|proj|svcacct|admin)-(?:[a-z]*\d+-)?+([\w-]{30,200})"
            rb"|([A-Za-z0-9]{20}T3BlbkFJ[A-Za-z0-9]{20}))"
        ),
    ),
    # NVIDIA, GitLab, Google
    (
        "an API key",
        (b"nvapi-", b"glpat-", b"AIza"),
        re.compile(rb"nvapi-([\w-]{30,200})|glpat-([\w-]{20,200})|AIza([\w-]{35})"),
    ),
)
# What stands before a token: the start, anything but a letter or digit, or an escape that ends
# in one ("\n", "%3D", "\u003d", a terminal's colour code).
_BEFORE_A_TOKEN: Final = re.compile(
    rb"(?:^|[^A-Za-z0-9]|\\[a-z]|(?:%|\\x)[0-9A-Fa-f]{2}|\\u[0-9A-Fa-f]{4}"
    rb"|(?:\x1b|\\x1b|\\u001b|\\033|\\e)\[[0-9;?]*[A-Za-z])\Z",
    re.IGNORECASE,
)
_SMALL_FILE_BYTES: Final = 1024 * 1024
# The longest thing before a token is a colour code with two colours, about 45 bytes.
_LOOK_BACK_BYTES: Final = 64
# Weights, arrays, meshes, images, sound and video: too large to be searched as a rule, so the
# user is not told about each one.
_BINARY_SUFFIXES: Final[tuple[str, ...]] = (
    *(".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".onnx.data", ".onnx_data"),
    *(".gguf", ".h5", ".hdf5", ".msgpack", ".model", ".npy", ".npz", ".parquet", ".arrow"),
    *(".stl", ".obj", ".dae", ".glb", ".ply", ".usd", ".usdc", ".usdz"),
    *(".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".exr", ".hdr"),
    *(".mp4", ".mkv", ".webm", ".avi", ".mov", ".wav", ".mp3", ".flac", ".ogg"),
)
_FEW_CHARACTERS: Final = 4  # "hf_xxxxxxxx" in a README is a placeholder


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


def _plain_name(name: str) -> str:
    """``name`` in lower case, with "_" for "-", without what a backup adds to it."""
    name = _BACKUP_ENDING.sub("", _COPY_MARK.sub("", name.lower()))
    name = _BACKUP_BEFORE_SUFFIX.sub("", name)
    return re.sub(r"[-\s]+", "_", name)


def is_private(path: Path) -> bool:
    """Whether ``path`` stays off the Hub for certain: by its name, or as a virtual environment.

    What cannot be looked at is not private: the walk that meets it has to report it.

    Example:
        >>> [is_private(Path(name)) for name in ("prod.Env", ".id_rsa.swp", "api_key.txt")]
        [True, True, False]
    """
    name = _plain_name(path.name)
    try:
        is_dir = path.is_dir()
        if is_dir and (path / "pyvenv.cfg").is_file():
            return True
    except OSError:
        is_dir = True
    patterns = _PRIVATE_NAMES if is_dir else (*_PRIVATE_NAMES, *_PRIVATE_FILES)
    # An editor's copy of id_rsa is .id_rsa.swp or #id_rsa#, and one of .netrc is #.netrc#.
    names = {name, name.lstrip(".#"), re.sub(r"^\.?#", "", name)}
    return any(fnmatchcase(known, pattern) for known in names for pattern in patterns)


def _is_doubtful(file: Path) -> bool:
    """Whether ``file``, relative to its package, may hold a secret going by its name.

    A folder is never doubtful itself, but a small text-like file in ``passwords/`` is.
    """
    if Path(_plain_name(file.name)).suffix not in _DOUBTFUL_SUFFIXES:
        return False
    for folder in file.parent.parts:
        for name in (_plain_name(folder), _plain_name(_CAMEL_CASE.sub("_", folder))):
            if _SECRET_WORD.search(name):
                return True
    for name in (_plain_name(file.name), _plain_name(_CAMEL_CASE.sub("_", file.name))):
        if _SECRET_WORD.search(name) or _TOKEN_WORD.search(_TOKEN_TABLE.sub("", name)):
            return True
    return False


def _readings(content: bytes) -> tuple[bytes, ...]:
    """``content``, and the plain text it holds if it is UTF-16 of either byte order."""
    return (content, content[::2], content[1::2]) if b"\0" in content else (content,)


def _secret_in(path: Path) -> str | None:
    """The kind of secret in a small file, or ``None``. Never the secret itself."""
    for text in _readings(path.read_bytes()):
        for kind, starts, pattern in _SECRET_TEXT:
            if not any(start in text for start in starts):
                continue
            match = pattern.search(text)
            while match:
                body = match[match.lastindex or 0]
                start = match.start()
                real = b"EXAMPLE" not in body and len(set(body)) > _FEW_CHARACTERS
                free = match.lastindex is None or _BEFORE_A_TOKEN.search(
                    text[max(0, start - _LOOK_BACK_BYTES) : start]
                )
                if real and free:
                    return kind
                match = pattern.search(text, start + 1)
    return None


def _is_text(path: Path) -> bool:
    with path.open("rb") as file:
        return any(b"\0" not in text for text in _readings(file.read(8192)))


def publishable_files(folder: Path) -> tuple[list[str], list[str], list[str]]:
    """What of ``folder`` goes to the Hub, and what does not.

    The one rule for everything that is uploaded: call it before reading any file of the
    package, the model card and the license files included. Left out are files that
    are secrets by their name for certain, environments, version control and caches, at any
    depth; linked folders and special files, which no upload follows, are listed with them.
    Show that list to the user (``left_out_note``).

    This goes by name and place, plus a look into files up to 1 MiB for private keys and the
    tokens of common services (``_SECRET_TEXT``). It does not know other passwords and keys in
    a file with an ordinary name, and cannot see that a file is a hard link to a file outside
    ``folder``, or what an archive (``.zip``, ``.tar``) or a compressed file holds.

    Args:
        folder: The folder about to be uploaded.

    Returns:
        ``(uploaded, left_out, unsearched)``: sorted paths relative to ``folder``. A left-out
        folder ends in ``/`` and stands for everything in it. ``unsearched`` are the uploaded
        files over 1 MiB, which were not searched for tokens. A weight, mesh or media file
        (``_BINARY_SUFFIXES``) of that size is not searched either, and is listed only if it
        is text.

    Raises:
        ROSConfigError: A link leads out of ``folder``, or to something in it that is left
            out (an upload follows file links, so the target's content would be published);
            the name of a text-like file suggests a secret (``api_key.txt``);
            a file holds a key or a token (the error names the file and the kind, never
            the value); or a file or folder cannot be read.

    Example:
        >>> import tempfile
        >>> package = Path(tempfile.mkdtemp())
        >>> for name in ("rskill.yaml", ".Env"):
        ...     _ = (package / name).write_text("")
        >>> publishable_files(package)
        (['rskill.yaml'], ['.Env'], [])
    """

    def _unreadable(exc: OSError) -> None:
        raise ROSConfigError(
            f"{folder}: cannot list {exc.filename!r} ({exc.strerror}), so its files would be "
            "missing from the upload."
        ) from exc

    root = folder.resolve()
    uploaded: list[str] = []
    left_out: list[str] = []
    unsearched: list[str] = []
    doubtful: list[str] = []
    for parent, dirs, files in folder.walk(on_error=_unreadable):
        for name in list(dirs):
            if is_private(parent / name):
                dirs.remove(name)  # not walked
                left_out.append(f"{(parent / name).relative_to(folder).as_posix()}/")
        for name in files:  # links to folders too
            path = parent / name
            relative = path.relative_to(folder).as_posix()
            if is_private(path):
                left_out.append(relative)
                continue
            try:
                if path.is_symlink():
                    _refuse_revealing_link(folder, relative, path.resolve(), root)
                if not path.is_file():
                    left_out.append(f"{relative}/" if path.is_dir() else relative)
                    continue
                small = path.stat().st_size <= _SMALL_FILE_BYTES
                kind = _secret_in(path) if small else None
                binary = name.lower().endswith(_BINARY_SUFFIXES)
                if not small and (not binary or _is_text(path)):
                    unsearched.append(relative)
            except (OSError, RuntimeError) as exc:  # RuntimeError: a link that leads to itself
                why = exc.strerror if isinstance(exc, OSError) else exc
                raise ROSConfigError(f"{path}: cannot be read ({why}).") from exc
            if kind is not None:
                raise ROSConfigError(
                    f"{folder}: {relative!r} holds what looks like {kind}, and an upload "
                    "would publish it. Remove it from the file, and replace the key or "
                    "token if the file was shared before."
                )
            if _is_doubtful(Path(relative)):
                doubtful.append(relative)
            uploaded.append(relative)
    if doubtful:
        raise ROSConfigError(
            f"{folder}: going by their names, these files may hold secrets: {sorted(doubtful)}. "
            "Delete them or move them out of the folder; rename one that is harmless."
        )
    return sorted(uploaded), sorted(left_out), sorted(unsearched)


def _refuse_revealing_link(folder: Path, link: str, target: Path, root: Path) -> None:
    inside = target.is_relative_to(root)
    if inside:
        relative = target.relative_to(root)
        if not any(is_private(root / part) for part in (relative, *relative.parents[:-1])):
            return
    why = "to a file that is never uploaded" if inside else "out of the package"
    raise ROSConfigError(
        f"{folder}: {link!r} is a link that leads {why}, and an upload would publish "
        "what it points to. Replace the link with the file itself, or remove it."
    )


def left_out_note(left_out: list[str], unsearched: list[str]) -> str:
    """What ``publishable_files`` left out or did not search, for the user; ``""`` for nothing.

    Example:
        >>> print(left_out_note(["eval/.env", ".venv/"], ["log.txt"]))
        Not uploaded (secrets, environments, caches, linked folders; rename what belongs):
          'eval/.env'
          '.venv/'
        One of these that was published before stays on the Hub: replace the secret it holds.
        Uploaded, but too large to be searched for keys and tokens (weights and media not listed):
          'log.txt'
    """
    lines: list[str] = []
    if left_out:
        lines += [
            "Not uploaded (secrets, environments, caches, linked folders; rename what belongs):",
            *(f"  {path!r}" for path in left_out),
            "One of these that was published before stays on the Hub: replace the secret it holds.",
        ]
    if unsearched:
        lines += [
            "Uploaded, but too large to be searched for keys and tokens "
            "(weights and media not listed):",
            *(f"  {path!r}" for path in unsearched),
        ]
    return "\n".join(lines)


@contextmanager
def only_these_files(folder: Path, files: Collection[str]) -> Iterator[Path]:
    """A temporary folder of links to ``files`` of ``folder``, for ``HfApi.upload_folder``.

    That call lists the folder again, so a file that appeared after ``publishable_files``
    would go up unchecked. An exact ``allow_patterns`` list takes minutes for a dataset of
    tens of thousands of files.

    Raises:
        ROSConfigError: One of ``files`` is gone, before the upload or at its end. The upload
            passes over such a file without a word.

    Example:
        >>> with TemporaryDirectory() as tmp:
        ...     for name in ("a.json", "late.json"):
        ...         _ = (Path(tmp) / name).write_text("{}")
        ...     with only_these_files(Path(tmp), ["a.json"]) as links:
        ...         [path.name for path in links.iterdir()]
        ['a.json']
    """
    with TemporaryDirectory() as tmp:
        links = Path(tmp)
        for name in files:
            link = links / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(folder.resolve() / name)
        _refuse_missing(folder, links, files, "Nothing was uploaded.")
        yield links
        _refuse_missing(folder, links, files, "The upload may lack them: run it again.")


def _refuse_missing(folder: Path, links: Path, files: Collection[str], so: str) -> None:
    if gone := sorted(name for name in files if not (links / name).is_file()):
        raise ROSConfigError(f"{folder}: these files disappeared after the check: {gone}. {so}")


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
