"""Whether a sidecar's reply comes from the sidecar that was asked for.

A sidecar is a server in a process of its own, found by its port. Another run may have put
its sidecar on that port, before the first request or between two, and a ZMQ socket connects
to the new one without a word. So every reply names what its sidecar loaded, under
``identity``, and a client compares that before it uses the reply.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from openral_core.exceptions import ROSConfigError

__all__ = ["require_sidecar_identity"]


def require_sidecar_identity(
    reply: object, expected: Mapping[str, Any], *, what: str, endpoint: str
) -> None:
    """Refuse a reply whose ``identity`` is not the expected one; take ``identity`` out of it.

    Args:
        reply: The decoded reply of the sidecar.
        expected: What the sidecar has to have loaded: each key must be in the reply's
            ``identity`` with an equal value. Empty for a client that has nothing to compare.
        what: The sidecar's name for the error message.
        endpoint: Its address for the error message.

    Raises:
        ROSConfigError: Another sidecar replied, or one that does not say what it loaded.

    Example:
        >>> reply = {"action": [0.1], "identity": {"model": "org/a@1", "dtype": "bf16"}}
        >>> require_sidecar_identity(reply, {"model": "org/a@1"}, what="X", endpoint="tcp://h:1")
        >>> reply
        {'action': [0.1]}
    """
    identity = reply.pop("identity", None) if isinstance(reply, dict) else None
    if not expected:
        return
    if not isinstance(identity, dict):
        raise ROSConfigError(
            f"the {what} sidecar at {endpoint} does not say what it loaded: it is older than this "
            "client, or another program. Stop it (`ss -ltnp` names its process), so that this run "
            "can start its own, or pick another port."
        )
    wrong = {
        key: identity.get(key) for key, value in expected.items() if identity.get(key) != value
    }
    if wrong:
        raise ROSConfigError(
            f"the {what} sidecar at {endpoint} serves {wrong}, not "
            f"{ {key: expected[key] for key in wrong} }. Another run has put its sidecar on this "
            "port: stop that one (`ss -ltnp` names its process), or pick another port."
        )
