"""The Cyclone DDS settings every ``openral`` command and deploy graph runs with.

Cyclone's own defaults do not fit a robot (``docs/reference/real-robot-middleware.md``):

* Only 32 programs per computer and ROS domain get a node (indexes 0-31). The next one ends with
  "error creating node: error not set", ``openral estop reset`` included.
* A program announces itself every 8 s. After a break of more than 10 s an E-STOP is then heard
  up to 7 s late.
* It asks for a receive buffer of 1 MiB, also where ``net.core.rmem_max`` allows more. Large depth
  clouds overflow it.

No heavy imports here: every command applies this before it does anything else.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Final

__all__ = [
    "CYCLONEDDS_URI_ENV",
    "CYCLONE_CONFIG",
    "apply_cyclone_config",
    "missing_cyclone_settings",
]

#: The env var Cyclone DDS reads its configuration from: inline XML or file paths.
CYCLONEDDS_URI_ENV: Final[str] = "CYCLONEDDS_URI"
#: 99 programs, each announcing itself once a second. Why 99: Cyclone's ports are
#: ``7410 + 250 * domain + 2 * index``, so 119 is the last index that stays inside its own domain,
#: and every announcement goes to every possible index, so a higher limit costs CPU all the time.
#: The largest deploy we ship has about 35 programs, and more while it starts.
CYCLONE_CONFIG: Final[str] = (
    "<CycloneDDS><Domain><Discovery>"
    "<MaxAutoParticipantIndex>99</MaxAutoParticipantIndex><SPDPInterval>1s</SPDPInterval>"
    "</Discovery>"
    # ``max`` alone: a computer that allows less gives what it has, and the program still starts.
    '<Internal><SocketReceiveBufferSize max="4MB"/></Internal>'
    "</Domain></CycloneDDS>"
)
_NEEDED: Final[tuple[str, ...]] = ("MaxAutoParticipantIndex", "SPDPInterval")


def apply_cyclone_config(env: MutableMapping[str, str]) -> str:
    """Give Cyclone room for 99 programs that find each other again within a second.

    Does nothing on another middleware. An operator's own (non-empty) ``CYCLONEDDS_URI`` is left
    as it is; a real deploy warns when it lacks one of the settings (``missing_cyclone_settings``).

    A program without the settings and one with them hear each other, also above index 32.

    Args:
        env: The environment of the command or launch, updated in place.

    Returns:
        Whose configuration is used: ``"openral"``, ``"operator"``, or ``"n/a"`` off Cyclone.

    Example:
        >>> env = {"RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"}
        >>> apply_cyclone_config(env), apply_cyclone_config(env)
        ('openral', 'openral')
        >>> env["CYCLONEDDS_URI"] = "file:///etc/mine.xml"
        >>> apply_cyclone_config(env)
        'operator'
        >>> apply_cyclone_config({})
        'n/a'
    """
    if "cyclonedds" not in env.get("RMW_IMPLEMENTATION", ""):
        return "n/a"
    if env.get(CYCLONEDDS_URI_ENV, "").strip() not in ("", CYCLONE_CONFIG):
        return "operator"
    env[CYCLONEDDS_URI_ENV] = CYCLONE_CONFIG
    return "openral"


def missing_cyclone_settings(env: Mapping[str, str]) -> list[str]:
    """The settings of ``CYCLONE_CONFIG`` that ``env``'s own ``CYCLONEDDS_URI`` does not make.

    Reads inline XML and a comma-separated list of (``file://``) paths. A file that cannot be
    read makes none. Looks for the names only: a value that is too small is not noticed.

    Example:
        >>> missing_cyclone_settings({"CYCLONEDDS_URI": "<SPDPInterval>1s</SPDPInterval>"})
        ['MaxAutoParticipantIndex']
        >>> missing_cyclone_settings({"CYCLONEDDS_URI": CYCLONE_CONFIG})
        []
    """
    value = env.get(CYCLONEDDS_URI_ENV, "").strip()
    text = value
    if not value.startswith("<"):
        text = ""
        for source in value.split(","):
            try:
                text += Path(source.strip().removeprefix("file://")).read_text()
            except (OSError, UnicodeDecodeError):
                continue
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).lower()
    return [name for name in _NEEDED if f"<{name.lower()}" not in text]
