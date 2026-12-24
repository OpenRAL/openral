"""The one rule for which rSkill weights a deployment may load.

The runner, the reasoner palette, the CLI preflight and the console manifest all ask here,
so the planner is never offered a skill the runner then refuses.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from openral_core.exceptions import ROSConfigError
from openral_core.schemas import RSkillLicensePosture

__all__ = [
    "ALLOW_NONCOMMERCIAL_ENV",
    "COMMERCIAL_DEPLOYMENT_ENV",
    "commercial_deployment_from_env",
    "license_blocks_loading",
]

#: ``1`` / ``true`` / ``yes`` / ``on`` on a commercial deployment.
COMMERCIAL_DEPLOYMENT_ENV = "OPENRAL_COMMERCIAL_DEPLOYMENT"
#: Set to ``"1"`` to acknowledge weights whose license does not clear commercial use: the
#: operator holds them for research, or has their own agreement or review.
ALLOW_NONCOMMERCIAL_ENV = "OPENRAL_ALLOW_NONCOMMERCIAL"


def commercial_deployment_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """Whether ``OPENRAL_COMMERCIAL_DEPLOYMENT`` declares a commercial deployment.

    ``1``, ``true``, ``yes`` and ``on`` do, in any letter case; ``0``, ``false``, ``no``,
    ``off``, empty and unset do not.

    Raises:
        ROSConfigError: Any other value. Read as "not commercial", a typo would load
            weights the operator meant to refuse.

    Example:
        >>> commercial_deployment_from_env({"OPENRAL_COMMERCIAL_DEPLOYMENT": "TRUE"})
        True
        >>> commercial_deployment_from_env({})
        False
    """
    raw = (os.environ if environ is None else environ).get(COMMERCIAL_DEPLOYMENT_ENV, "")
    value = raw.strip().casefold()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"", "0", "false", "no", "off"}:
        return False
    raise ROSConfigError(
        f"{COMMERCIAL_DEPLOYMENT_ENV}={raw!r} is not a yes or a no. Use 1, true, yes or on "
        "for a commercial deployment; 0, false, no, off or unset otherwise."
    )


def license_blocks_loading(
    posture: RSkillLicensePosture,
    *,
    commercial_deployment: bool | None = None,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Whether weights under ``posture`` may not be loaded in this deployment.

    A commercial deployment refuses every posture that does not clear commercial use,
    ``proprietary`` (vendor terms), ``llama2`` and ``unknown`` included, unless
    ``OPENRAL_ALLOW_NONCOMMERCIAL=1``.

    Args:
        posture: The rSkill manifest's ``license``.
        commercial_deployment: The deployment's kind; ``None`` reads it from the environment.
        environ: The environment to read; ``os.environ`` when ``None``.

    Raises:
        ROSConfigError: ``OPENRAL_COMMERCIAL_DEPLOYMENT`` is read and is neither yes nor no.

    Example:
        >>> nc = RSkillLicensePosture.NVIDIA_NON_COMMERCIAL
        >>> license_blocks_loading(nc, commercial_deployment=True, environ={})
        True
        >>> license_blocks_loading(nc, commercial_deployment=False, environ={})
        False
        >>> license_blocks_loading(
        ...     RSkillLicensePosture.UNKNOWN, commercial_deployment=True, environ={}
        ... )
        True
    """
    if commercial_deployment is None:
        commercial_deployment = commercial_deployment_from_env(environ)
    if not commercial_deployment or posture.allows_commercial_use:
        return False
    env = os.environ if environ is None else environ
    return env.get(ALLOW_NONCOMMERCIAL_ENV, "0") != "1"
