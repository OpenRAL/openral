"""Which sidecar a request is for, and whether the reply comes from that one.

A sidecar is a server in a process of its own, found by its port. Another run may have put
its sidecar on that port, before the first request or between two, and a ZMQ socket connects
to the new one without a word. So every reply names what its sidecar loaded, under
``identity``, and a client compares that before it uses the reply.

``identity`` also holds the ``instance``, an id of that one process: another run may have
loaded the same. A client learns it from the answer to its first ``ping`` and sends it along
with every other request, ``close`` included. A sidecar answers a request that names another
instance, or none, with an error, before it does any part of it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from openral_core.exceptions import ROSConfigError

__all__ = ["SIDECAR_INSTANCE_ENV", "require_sidecar_identity"]

#: The ``instance`` a sidecar takes from whoever starts it, who then knows its own child
#: among the sidecars that answer. The servers in ``tools/`` run in venvs of their own and
#: repeat the name; without the variable a server makes an id up.
SIDECAR_INSTANCE_ENV = "OPENRAL_SIDECAR_INSTANCE"


def require_sidecar_identity(
    reply: object,
    expected: Mapping[str, Any],
    *,
    what: str,
    endpoint: str,
    instance: str | None = None,
    child: str | None = None,
    hint: str = "",
) -> str:
    """Refuse a reply whose ``identity`` is not the expected one; take ``identity`` out of it.

    Args:
        reply: The decoded reply of the sidecar.
        expected: What the sidecar has to have loaded: each key must be in the reply's
            ``identity`` with an equal value. Empty for a client that has nothing to compare.
        what: The sidecar's name for the error message.
        endpoint: Its address for the error message.
        instance: The process that was asked; ``None`` before the first answer.
        child: The ``instance`` of the process the client started itself, for the message.

        hint: Sentences for the message on how to pick another port, or not to need one.

    Returns:
        The ``instance`` that replied, for the next request.

    Raises:
        ROSConfigError: Another sidecar replied, or one that does not say what it loaded or
            which process it is.

    Example:
        >>> reply = {"action": [0.1], "identity": {"model": "org/a@1", "instance": "5f0c"}}
        >>> require_sidecar_identity(reply, {"model": "org/a@1"}, what="X", endpoint="tcp://h:1")
        '5f0c'
        >>> reply
        {'action': [0.1]}
    """
    hint = f" {hint}" if hint else ""
    identity = reply.pop("identity", None) if isinstance(reply, dict) else None
    if not isinstance(identity, dict) or not isinstance(identity.get("instance"), str):
        raise ROSConfigError(
            f"the {what} sidecar at {endpoint} does not say what it loaded, or which process it "
            "is: it is older than this client, or another program. Stop it (`ss -ltnp` names "
            f"its process), so that this run can start its own, or pick another port.{hint}"
        )
    wrong = {
        key: identity.get(key, "(not named)")
        for key, value in expected.items()
        if key not in identity or identity[key] != value
    }
    if wrong:
        serves = (
            f"the {what} sidecar at {endpoint} serves {wrong}, not "
            f"{ {key: expected[key] for key in wrong} }. "
        )
        if child is not None and identity["instance"] == child:
            raise ROSConfigError(
                f"{serves}No other run is involved: this run has just started it, and it loaded "
                "something else than it was asked for."
            )
        raise ROSConfigError(
            f"{serves}Another run, or an earlier one of yours that was killed, has put its sidecar "
            "on this port: stop that one (`ss -ltnp` names its process), or pick another port."
            f"{hint}"
        )
    answered: str = identity["instance"]
    if instance not in (None, answered):
        raise ROSConfigError(
            f"the {what} sidecar at {endpoint} is another process than the one this run was "
            "working with. That one has ended, and what it kept (a scene, an episode's history) "
            "is gone; the new one may belong to another run and did nothing for this request."
        )
    return answered
