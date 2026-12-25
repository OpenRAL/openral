"""Shared single-file fetcher for pinned, SHA-256-verified upstream assets.

The pinned-git-SHA + per-file SHA-256 download used to live privately in
``_g1_walking``; the Unitree H2 description (``_unitree_h2_assets``) needs the
same fail-closed fetch, so ONE copy lives here. A raw file URL at a pinned
commit is fetched into a temporary file of its own next to its destination,
hashed, and atomically renamed into place only when the digest matches — the
cache path is either absent or a verified file, never partial or unverified.

A public file host sometimes refuses for a moment (raw.githubusercontent.com: ``503
Backend.max_conn reached``), so a transient failure is tried again, at most
``_MAX_ATTEMPTS`` times and with a warning each time. Any other failure is final at once.
"""

from __future__ import annotations

import datetime
import email.utils
import hashlib
import http.client
import os
import random
import ssl
import time
import urllib.error
import urllib.request
import uuid
from typing import TYPE_CHECKING

import structlog
from openral_core.exceptions import ROSConfigError

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["fetch_pinned_file", "is_download_failure", "sha256_file"]

log = structlog.get_logger(__name__)

_MAX_ATTEMPTS = 4
_FIRST_PAUSE_S = 1.0  # doubled for each further retry, plus up to half of it at random
_MAX_RETRY_AFTER_S = 30.0  # the longest pause a server's Retry-After can ask for
_SOCKET_TIMEOUT_S = 60.0  # to connect, and the longest a transfer may stand still
_TRANSIENT_HTTP = frozenset({429, 500, 502, 503, 504})
# A refused connection or an unknown host is not here: that is an offline machine, and a
# caller that can do without the file should learn it at once. Nor is a connection that is
# never made (``_is_transient``): behind a firewall every attempt would wait in full.
_TRANSIENT_ERRORS = (
    TimeoutError,
    ConnectionResetError,  # also http.client.RemoteDisconnected
    ConnectionAbortedError,
    BrokenPipeError,
    ssl.SSLEOFError,
)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of the file at ``path`` (streamed, 1 MiB chunks).

    Example:
        >>> import tempfile, pathlib
        >>> p = pathlib.Path(tempfile.mkdtemp()) / "empty"
        >>> _ = p.write_bytes(b"")
        >>> sha256_file(p)[:12]
        'e3b0c44298fc'
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_pinned_file(
    url: str,
    expected_sha256: str,
    destination: Path,
    *,
    what: str,
    user_agent: str = "OpenRAL-pinned-assets",
) -> None:
    """Download ``url`` to ``destination`` unless a verified copy is already cached.

    A cached file whose digest matches is reused without network access. A
    fresh download lands in ``.<name>.<uuid>.tmp`` beside the destination and is
    ``os.replace``-d into place only after its SHA-256 matches — concurrent
    fetchers race benignly (each rename installs identical verified bytes).

    HTTP 429, 500, 502, 503 and 504, a server that goes silent for 60 s and a cut
    connection are tried again, up to 4 attempts in all, after growing pauses (or the
    server's ``Retry-After``, up to 30 s). Each retry logs ``pinned_files.download_retry``.
    Nothing else is tried again: not another HTTP error, not a host that cannot be reached,
    not a wrong digest.

    There is no limit for the whole file: a slow download may take as long as it needs. Only
    60 s without a single byte end an attempt, so a server that sends a byte now and then, in
    the headers, the chunk sizes or the body, can hold the download until the caller ends it.
    The pinned hosts are trusted not to.

    Args:
        url: Raw-file URL at a pinned commit (never a branch).
        expected_sha256: Hex SHA-256 the downloaded bytes must have.
        destination: Final cache path; parent directories are created.
        what: Human label for error messages (e.g. ``"Unitree H2 asset 'x.stl'"``).
        user_agent: HTTP ``User-Agent`` header.

    Raises:
        ROSConfigError: The download fails (the message says after how many attempts),
            or the bytes fail SHA-256 verification (fail-closed: nothing is installed).
    """
    if destination.is_file() and sha256_file(destination) == expected_sha256:
        return
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ROSConfigError(f"Cannot create the cache directory for {what}: {exc}") from exc
    try:
        _download(request, temporary, what=what)
        actual_sha256 = sha256_file(temporary)
        if actual_sha256 != expected_sha256:
            raise ROSConfigError(
                f"{what} failed SHA-256 verification: expected {expected_sha256}, "
                f"got {actual_sha256}."
            )
        try:
            os.replace(temporary, destination)
        except OSError as exc:
            raise ROSConfigError(f"Cannot install verified {what} into the cache: {exc}") from exc
    finally:  # Ctrl+C too
        _discard_temporary(temporary)


def _download(request: urllib.request.Request, temporary: Path, *, what: str) -> None:
    """Download into ``temporary``, trying a transient failure again; else ``ROSConfigError``."""
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            _download_once(request, temporary)
            return
        except (OSError, http.client.HTTPException) as exc:
            if attempt == _MAX_ATTEMPTS or not _is_transient(exc):
                tried = "1 attempt" if attempt == 1 else f"{attempt} attempts"
                raise ROSConfigError(
                    f"Could not download pinned {what} after {tried}: {exc}"
                ) from exc
            pause_s = _pause_s(exc, attempt)
            log.warning(
                "pinned_files.download_retry",
                file=what,
                url=request.full_url,
                reason=str(exc),
                failed_attempt=attempt,
                max_attempts=_MAX_ATTEMPTS,
                pause_s=round(pause_s, 2),
            )
            time.sleep(pause_s)


def _download_once(request: urllib.request.Request, temporary: Path) -> None:
    with (
        urllib.request.urlopen(request, timeout=_SOCKET_TIMEOUT_S) as response,
        temporary.open("wb") as output,
    ):
        received = 0
        try:
            while chunk := response.read1(1024 * 1024):  # as it arrives
                received += output.write(chunk)
        except http.client.IncompleteRead as exc:
            raise ConnectionAbortedError(f"connection cut after {received} bytes") from exc
        # http.client ends a cut body like a complete one; only the length tells.
        length = response.headers.get("Content-Length")
        if length is not None and length.isdigit() and received < int(length):
            raise ConnectionAbortedError(f"connection cut after {received} of {length} bytes")


def _is_transient(exc: BaseException) -> bool:
    """Whether the same request may well succeed a moment later."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _TRANSIENT_HTTP
    # urllib wraps what fails before the request is out (connect, TLS, sending) in a URLError.
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        return isinstance(reason, _TRANSIENT_ERRORS) and not isinstance(reason, TimeoutError)
    return isinstance(exc, _TRANSIENT_ERRORS)


def _pause_s(exc: BaseException, attempt: int) -> float:
    """Seconds before the next attempt: growing, or the server's ``Retry-After`` if longer."""
    pause_s = _FIRST_PAUSE_S * 2.0 ** (attempt - 1) * random.uniform(1.0, 1.5)
    value = exc.headers.get("Retry-After") if isinstance(exc, urllib.error.HTTPError) else None
    if value is None:
        return pause_s
    try:  # seconds, or an HTTP date
        asked_s = float(value)
    except ValueError:
        try:
            at = email.utils.parsedate_to_datetime(value)
        except (ValueError, OverflowError):  # no date, or numbers beyond any date
            return pause_s
        # "-0000" parses as a date without a zone; HTTP dates are UTC.
        at = at.replace(tzinfo=at.tzinfo or datetime.UTC)
        asked_s = (at - datetime.datetime.now(datetime.UTC)).total_seconds()
    return max(pause_s, min(asked_s, _MAX_RETRY_AFTER_S))


def _discard_temporary(temporary: Path) -> None:
    """Best-effort removal of a partial download; never masks the caller's error.

    Runs however the fetch ends; after a success the file is gone already. If the cache directory
    turned read-only, ``unlink`` itself fails: that is logged (the stray
    ``.<name>.<uuid>.tmp`` is harmless — it is never read as a verified file) and
    the caller still raises its own error.
    """
    try:
        temporary.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("pinned_files.temp_cleanup_failed", path=str(temporary), error=str(exc))


def is_download_failure(exc: BaseException) -> bool:
    """Whether ``exc`` (or anything in its ``__cause__`` chain) is a network fetch failure.

    Separates "the pinned file could not be downloaded" (an unavailable
    dependency: tests skip, the asset resolver reports ``AssetFetchError``) from
    "the bytes failed SHA-256 verification" or a local cache error, which are
    integrity / configuration failures that must never be skipped.

    Args:
        exc: An exception raised while fetching, possibly wrapped several times.

    Returns:
        ``True`` when a ``urllib.error.URLError`` (HTTP or connection error),
        ``TimeoutError`` or ``ConnectionError`` appears in the cause chain.

    Example:
        >>> import urllib.error
        >>> from openral_core.exceptions import ROSConfigError
        >>> try:
        ...     try:
        ...         raise urllib.error.URLError("offline")
        ...     except urllib.error.URLError as cause:
        ...         raise ROSConfigError("Could not download pinned x") from cause
        ... except ROSConfigError as err:
        ...     is_download_failure(err)
        True
        >>> is_download_failure(ROSConfigError("x failed SHA-256 verification"))
        False
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, (urllib.error.URLError, TimeoutError, ConnectionError)):
            return True
        seen.add(id(current))
        current = current.__cause__
    return False
