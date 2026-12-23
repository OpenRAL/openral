"""The opt-in for ``tests/hil/``, and its shared helpers.

These tests connect to a real robot and some move it, so they run only when a person asks for
them: ``pytest --hil``, which ``just hil <robot>`` passes. Any other command that collects this
directory (``just test-changed-run``, ``pytest tests``, an IDE) reports each file as skipped.

No file is exempt. ``READ_ONLY_HIL`` in ``.claude/hooks/ask-before-motion.py`` lists the modules
that never energise a motor, so that an agent may run one by name without a prompt. That is not
the same as harmless when nobody asked: ``test_openarm_deploy.py`` ends by e-stopping the deploy
it attaches to, and ``test_openarm_can_live.py`` opens the motor bus.

Limit: ``--noconftest`` drops this file, and with it the rule. The per-robot gates still apply.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable
from pathlib import Path

import pytest


class _NotAskedFor(pytest.Module):
    """A hardware test file that is reported, not imported: importing one probes the robot."""

    def collect(self) -> Iterable[pytest.Item | pytest.Collector]:
        pytest.skip(
            "hardware test: pass --hil to run it on a robot (just hil <robot>)",
            allow_module_level=True,
        )


def pytest_pycollect_makemodule(
    module_path: Path, parent: pytest.Collector
) -> pytest.Module | None:
    """Replace every test file here by its skip, unless the command says ``--hil``."""
    if parent.config.getoption("--hil", default=False):
        return None
    module: _NotAskedFor = _NotAskedFor.from_parent(parent, path=module_path)
    return module


@pytest.hookimpl(wrapper=True)
def pytest_collect_file(
    parent: pytest.Collector,
) -> Generator[None, list[pytest.Collector], list[pytest.Collector]]:
    """Drop the collectors other plugins add: ``--doctest-modules`` imports every file."""
    collectors = yield
    if parent.config.getoption("--hil", default=False):
        return collectors
    return [found for found in collectors if isinstance(found, _NotAskedFor)]


def _installed_slot_rskill(embodiment: str) -> Path | None:
    """Manifest path of an installed rSkill that drives *embodiment* by slots.

    Some cells run a policy that is not distributable — a customer task, or a
    checkpoint whose weights cannot be published — so it is installed from a
    private Hub repo (``openral rskill install <repo-id>``) rather than shipped
    in ``rskills/``. A test that needs such a policy's ``action_contract.slots``
    therefore resolves it through the local registry instead of the source
    tree, and skips where the cell has no matching install.

    Returns the first installed manifest tagged for *embodiment* whose action
    contract declares slots, or ``None`` when there is none. A registry that
    cannot be read counts as "none" — these are lab-gated tests, and an
    unreadable registry must skip them, never fail them.

    Args:
        embodiment: Embodiment tag to require, e.g. ``"openarm"``.

    Returns:
        Path to the installed ``rskill.yaml``, or ``None``.

    Example:
        >>> _installed_slot_rskill("no_such_embodiment") is None
        True
    """
    from openral_core.exceptions import ROSConfigError
    from openral_core.schemas import RSkillManifest
    from openral_rskill.loader import rSkill

    try:
        entries = rSkill.list_installed()
    except (ROSConfigError, ValueError):  # reason: corrupt registry -> skip, never fail
        return None
    for entry in entries:
        if embodiment not in entry.embodiment_tags:
            continue
        candidate = Path(entry.manifest_path)
        if not candidate.is_file():
            continue
        try:
            manifest = RSkillManifest.from_yaml(str(candidate))
        except (ROSConfigError, ValueError):  # reason: a stale row is not a usable policy
            continue
        contract = manifest.action_contract
        if contract is not None and contract.slots:
            return candidate
    return None
