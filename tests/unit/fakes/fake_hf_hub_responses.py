"""Hugging Face Hub error responses, recorded, for tests that classify download failures.

Each entry is the status and error headers the Hub returned on 2026-12-10 to an
anonymous ``HEAD .../resolve/...`` (what ``hf_hub_download`` sends first).
``hub_error`` turns one into the exception ``huggingface_hub`` itself raises for
it, through its own ``hf_raise_for_status``, so the error class comes from the
client's real mapping, not from the test.

Two entries could not be recorded and are written by hand, marked
``recorded=False``: a 503 (no outage to record) and the 401 the Hub sends for a
rejected token (it ignores a bad token on a public repo).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class HubResponse:
    """One Hub reply: the request URL, status and error headers."""

    url: str
    status: int
    headers: dict[str, str] = field(default_factory=dict)
    recorded: bool = True


HUB_RESPONSES: dict[str, HubResponse] = {
    # A repo that does not exist answers 401 to an anonymous client.
    "repo_not_found": HubResponse(
        "https://huggingface.co/OpenRAL/zz825-unpublished-weights/resolve/main/config.json",
        401,
        {"X-Error-Message": "Invalid username or password."},
    ),
    "revision_not_found": HubResponse(
        "https://huggingface.co/lerobot/smolvla_base/resolve/zz-no-such-revision/config.json",
        404,
        {
            "X-Error-Code": "RevisionNotFound",
            "X-Error-Message": "Invalid rev id: zz-no-such-revision",
        },
    ),
    "entry_not_found": HubResponse(
        "https://huggingface.co/lerobot/smolvla_base/resolve/main/zz-no-such-file.json",
        404,
        {"X-Error-Code": "EntryNotFound", "X-Error-Message": "Entry not found"},
    ),
    "gated": HubResponse(
        "https://huggingface.co/meta-llama/Llama-3.1-8B/resolve/main/config.json",
        401,
        {
            "X-Error-Code": "GatedRepo",
            "X-Error-Message": "Access to model meta-llama/Llama-3.1-8B is restricted. You must "
            "have access to it and be authenticated to access it. Please log in.",
        },
    ),
    "token_rejected": HubResponse(
        "https://huggingface.co/api/models/OpenRAL/private-repo/revision/main",
        401,
        {"X-Error-Message": "Invalid credentials in Authorization header"},
        recorded=False,
    ),
    "unavailable": HubResponse(
        "https://huggingface.co/lerobot/smolvla_base/resolve/main/config.json",
        503,
        recorded=False,
    ),
}


def hub_error(name: str) -> Exception:
    """The exception ``huggingface_hub`` raises for ``HUB_RESPONSES[name]``.

    Example:
        >>> type(hub_error("revision_not_found")).__name__
        'RevisionNotFoundError'
    """
    import httpx

    # reason: exported at runtime, not listed in the stub
    from huggingface_hub.utils import hf_raise_for_status  # type: ignore[attr-defined]

    reply = HUB_RESPONSES[name]
    response = httpx.Response(
        reply.status, headers=reply.headers, request=httpx.Request("HEAD", reply.url)
    )
    try:
        hf_raise_for_status(response)
    except Exception as exc:  # reason: this is the exception under test
        return exc
    raise AssertionError(f"hf_raise_for_status accepted {name!r}")


def failing_hub_download(name: str) -> Callable[..., str]:
    """A stand-in for ``huggingface_hub.hf_hub_download`` that raises ``hub_error(name)``.

    Example:
        >>> failing_hub_download("unavailable")  # doctest: +ELLIPSIS
        <function ...>
    """

    def download(**_kw: object) -> str:
        raise hub_error(name)

    return download
