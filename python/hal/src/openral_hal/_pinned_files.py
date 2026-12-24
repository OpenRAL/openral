"""Shared single-file fetcher for pinned, SHA-256-verified upstream assets.

The pinned-git-SHA + per-file SHA-256 download used to live privately in
``_g1_walking``; the Unitree H2 description (``_unitree_h2_assets``) needs the
same fail-closed fetch, so ONE copy lives here. A raw file URL at a pinned
commit is fetched into a per-process temporary file next to its destination,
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
_SOCKET_TIMEOUT_S = 60.0
_TRANSIENT_HTTP = frozenset({429, 500, 502, 503, 504})
# A refused connection or an unknown host is not here: that is an offline machine, and a
# caller that can do without the file should learn it at once.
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
    time_limit_s: float = 300.0,
) -> None:
    """Download ``url`` to ``destination`` unless a verified copy is already cached.

    A cached file whose digest matches is reused without network access. A
    fresh download lands in ``.<name>.<pid>.tmp`` beside the destination and is
    ``os.replace``-d into place only after its SHA-256 matches — concurrent
    fetchers race benignly (each rename installs identical verified bytes).

    HTTP 429, 500, 502, 503 and 504, a timeout and a cut connection are tried again, up to
    4 attempts in all, after growing pauses (or the server's ``Retry-After``, up to 30 s).
    Each retry logs ``pinned_files.download_retry``. Nothing else is tried again: not
    another HTTP error, not an unreachable host, not a wrong digest.

    Args:
        url: Raw-file URL at a pinned commit (never a branch).
        expected_sha256: Hex SHA-256 the downloaded bytes must have.
        destination: Final cache path; parent directories are created.
        what: Human label for error messages (e.g. ``"Unitree H2 asset 'x.stl'"``).
        user_agent: HTTP ``User-Agent`` header.
        time_limit_s: Limit for the whole file, all attempts and pauses together. It is
            checked between reads, and one read waits at most 60 s.

    Raises:
        ROSConfigError: The download fails (the message says after how many attempts),
            or the bytes fail SHA-256 verification (fail-closed: nothing is installed).
    """
    if destination.is_file() and sha256_file(destination) == expected_sha256:
        return
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ROSConfigError(f"Cannot create the cache directory for {what}: {exc}") from exc
    _download(request, temporary, what=what, deadline=time.monotonic() + time_limit_s)
    actual_sha256 = sha256_file(temporary)
    if actual_sha256 != expected_sha256:
        _discard_temporary(temporary)
        raise ROSConfigError(
            f"{what} failed SHA-256 verification: expected {expected_sha256}, got {actual_sha256}."
        )
    try:
        os.replace(temporary, destination)
    except OSError as exc:
        _discard_temporary(temporary)
        raise ROSConfigError(f"Cannot install verified {what} into the cache: {exc}") from exc


def _download(
    request: urllib.request.Request, temporary: Path, *, what: str, deadline: float
) -> None:
    """Download into ``temporary``, trying a transient failure again; else ``ROSConfigError``."""
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            _download_once(request, temporary, deadline)
            return
        except (OSError, http.client.HTTPException) as exc:
            pause_s = _pause_s(exc, attempt)
            out_of_time = time.monotonic() + pause_s >= deadline
            if attempt == _MAX_ATTEMPTS or not _is_transient(exc) or out_of_time:
                _discard_temporary(temporary)
                tried = "1 attempt" if attempt == 1 else f"{attempt} attempts"
                if _is_transient(exc) and out_of_time:
                    tried += " (no time left for another)"
                raise ROSConfigError(
                    f"Could not download pinned {what} after {tried}: {exc}"
                ) from exc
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


def _download_once(request: urllib.request.Request, temporary: Path, deadline: float) -> None:
    timeout_s = max(0.001, min(_SOCKET_TIMEOUT_S, deadline - time.monotonic()))
    with (
        urllib.request.urlopen(request, timeout=timeout_s) as response,
        temporary.open("wb") as output,
    ):
        received = 0
        try:
            # read1 returns what one read of the socket brought, so a trickling server
            # cannot hold the loop past the deadline.
            while chunk := response.read1(1024 * 1024):
                received += output.write(chunk)
                if time.monotonic() > deadline:
                    raise TimeoutError(f"time limit reached after {received} bytes")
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
    # urllib wraps what fails before the answer (connect, TLS, sending) in a URLError.
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return isinstance(reason, _TRANSIENT_ERRORS)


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
    """Best-effort removal of a partial download; never masks the caller's typed error.

    Runs while a ``ROSConfigError`` is about to be raised. If the cache directory
    turned read-only, ``unlink`` itself fails: that is logged (the stray
    ``.<name>.<pid>.tmp`` is harmless — it is never read as a verified file) and
    the caller still raises its own typed error.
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
