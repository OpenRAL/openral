"""Resolve a ``SimEnvironment`` config into concrete env + policy objects.

The factory is the single place the eval runner asks: "given this YAML, what
do I actually instantiate?".  It dispatches to the right registry entry, runs
the optional rSkill loader for bare rSkill references, and returns objects
ready for ``openral_sim.SimRunner`` to tick against.

Adding a new backend is one decorator line in
``openral_sim.{policies,backends}``; nothing in this file needs to change.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openral_core import (
    ALLOW_NONCOMMERCIAL_ENV,
    RSkillLicensePosture,
    commercial_deployment_from_env,
    license_blocks_loading,
)
from openral_core.exceptions import ROSConfigError
from openral_rskill.loader import check_deployment_license

from openral_sim.policies._policy_loading import load_manifest_for_spec
from openral_sim.registry import POLICIES, ROBOTS, SCENES

if TYPE_CHECKING:
    from openral_core import RobotDescription, SimEnvironment

    from openral_sim.policy import PolicyAdapter
    from openral_sim.rollout import SimRollout

#: Policies that load no weights, so no license applies.
_MOCK_POLICY_IDS = frozenset({"zero", "random"})


def make_env(env_cfg: SimEnvironment) -> SimRollout:
    """Build the simulated environment described by ``env_cfg``.

    Args:
        env_cfg: Validated ``openral_core.SimEnvironment`` config.

    Returns:
        A ``openral_sim.rollout.SimRollout`` ready for
        ``reset`` / ``step``.

    Raises:
        openral_core.exceptions.ROSConfigError: If
            ``env_cfg.scene.id`` is not registered, or its
            ``backend_options`` fail the backend's declared options model.
    """
    factory = SCENES.get(env_cfg.scene.id)
    SCENES.validate_options(env_cfg.scene.id, env_cfg.scene.backend_options)
    return factory(env_cfg)


def _check_policy_license(env_cfg: SimEnvironment) -> None:
    """Refuse weights a commercial deployment may not load, as the skill runner does.

    ``weights_uri`` names an rSkill, whose manifest carries the license, or a raw
    checkpoint, which carries none and so counts as an unknown license.
    """
    spec = env_cfg.vla
    if spec.id in _MOCK_POLICY_IDS or not commercial_deployment_from_env():
        return
    manifest = load_manifest_for_spec(spec)
    if manifest is not None:
        check_deployment_license(manifest)
    elif license_blocks_loading(RSkillLicensePosture.UNKNOWN):
        raise ROSConfigError(
            f"policy {spec.id!r}: {spec.weights_uri!r} has no rSkill manifest, so its "
            "license is unknown and a commercial deployment refuses it (CLAUDE.md §1.9). "
            "Point at an rSkill, or, once you have checked the license, set: "
            f"export {ALLOW_NONCOMMERCIAL_ENV}=1"
        )


def make_policy(env_cfg: SimEnvironment) -> PolicyAdapter:
    """Build the VLA / policy adapter described by ``env_cfg.vla``.

    Args:
        env_cfg: Validated ``openral_core.SimEnvironment`` config.

    Returns:
        A ``openral_sim.policy.PolicyAdapter`` ready for
        ``reset`` / ``step``.

    Raises:
        openral_core.exceptions.ROSConfigError: If
            ``env_cfg.vla.id`` is not registered, or this is a commercial
            deployment and the weights are not cleared for commercial use.
    """
    factory = POLICIES.get(env_cfg.vla.id)
    _check_policy_license(env_cfg)
    return factory(env_cfg)


def make_robot(env_cfg: SimEnvironment) -> RobotDescription | None:
    """Resolve the robot description for ``env_cfg.robot_id`` if registered.

    Returns ``None`` when no robot factory is registered — the eval layer
    does not require a ``RobotDescription`` to run, but having one
    lets the runner emit capability checks against the
    ``RSkillManifest`` of the loaded skill.

    Args:
        env_cfg: Validated ``openral_core.SimEnvironment`` config.

    Returns:
        The matching ``openral_core.RobotDescription`` or ``None``.
    """
    if env_cfg.robot_id not in ROBOTS:
        return None
    return ROBOTS.get(env_cfg.robot_id)()
