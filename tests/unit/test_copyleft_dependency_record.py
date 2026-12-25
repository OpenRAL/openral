"""The LGPL dependencies this repo keeps are the ones it records.

Every package here is Apache-2.0 and copyleft dependencies need a recorded
exception (``docs/decisions.md``); GPL and AGPL ones stay out. ``uv.lock`` has names but
no licenses, so the GPL-family packages in it are listed here. An installed
package that is GPL-family by its own metadata and is not listed fails until someone
decides about it.
"""

from __future__ import annotations

from importlib.metadata import distributions
from pathlib import Path

import tomllib

_ROOT = Path(__file__).resolve().parents[2]
#: docutils is public domain / BSD; one optional Emacs file in its sdist is GPL.
_NOT_COPYLEFT = {"docutils"}
_ACCEPTED_LGPL = {
    "easydict",
    "num2words",
    "pycairo",
    "pygame",
    "pygobject",
    "pynput",
    "python-xlib",
    "pyudev",
    "qpsolvers",
    "zeroconf",
}
#: Removed on purpose: quadprog is GPL-2.0-or-later (robosuite asks for it), jetson-stats AGPL-3.0.
_REJECTED = {"quadprog", "jetson-stats"}


def _gpl_family() -> set[str]:
    found = set()
    for dist in distributions():
        meta = dist.metadata
        license_text = " ".join(
            [
                meta.get("License-Expression") or "",
                (meta.get("License") or "").partition("\n")[0],
                *(c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")),
            ]
        )
        if "GPL" in license_text:
            found.add(meta["Name"].lower())
    return found - _NOT_COPYLEFT


def test_every_gpl_family_dependency_is_recorded() -> None:
    lock = tomllib.loads((_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {package["name"] for package in lock["package"]}
    assert not locked & _REJECTED, "a GPL/AGPL package is back in uv.lock"
    assert locked >= _ACCEPTED_LGPL, "a package left uv.lock: drop its record"
    notice = (_ROOT / "NOTICE").read_text(encoding="utf-8").lower()
    decisions = (_ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    for name in _ACCEPTED_LGPL:
        assert f"- {name} (" in notice, f"{name} is not in NOTICE"
        assert f"`{name}`" in decisions, f"{name} has no exception in docs/decisions.md"


def test_no_installed_gpl_family_dependency_is_unlisted() -> None:
    unlisted = _gpl_family() - _ACCEPTED_LGPL
    assert not unlisted, (
        f"GPL-family packages without a record: {sorted(unlisted)}. An environment from before "
        "quadprog and jetson-stats were removed keeps them. Remove them with "
        "`uv pip uninstall quadprog jetson-stats`."
    )


def test_notice_describes_the_public_private_boundary() -> None:
    """WAM and fleet implementations are not in this repo, and a commercial product exists."""
    notice = " ".join((_ROOT / "NOTICE").read_text(encoding="utf-8").split())
    assert "OpenRAL Pro" in notice
    assert "There is no commercial" not in notice
    assert "fleet orchestration, examples" not in notice
