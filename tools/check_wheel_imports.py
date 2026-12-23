"""Import every module of every installed ``openral-*`` wheel, away from a checkout.

A module that reads a repository file at import, or imports a package its wheel does not
declare, works in a clone and fails for a user who installed from PyPI. Run it with a venv
that holds the built wheels and nothing from this repository::

    /tmp/venv/bin/python tools/check_wheel_imports.py              # every openral_* package
    /tmp/venv/bin/python tools/check_wheel_imports.py openral_hal  # only these

An ``ImportError`` that names one of ``_OPTIONAL`` is reported, not refused, when that module
is not installed: it comes from an extra, a robot SDK or the ROS 2 installation. Anything else
exits 1, an installed one that lost a name included.

Standard library only, so it runs in a venv that has just the wheels.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import pkgutil
import sys
from pathlib import Path

#: Top-level modules that may be absent: an extra, a vendor SDK or ROS 2 provides them. Some
#: base wheels bring one (openral-hal: torch, lerobot), and then it must work.
_OPTIONAL = frozenset(
    {
        "cv2",
        "gi",
        "gymnasium",
        "leapp",
        "lerobot",
        "mujoco",
        "openral_msgs",
        "openral_safety",
        "pyarrow",
        "pyrealsense2",
        "rclpy",
        "robosuite",
        "rosbag2_py",
        "torch",
        "transformers",
    }
)

#: Vendored copy -> the upstream module that replaces it. Both register the same names, so
#: the copy cannot be imported (and is not used) where upstream ships it.
_SUPERSEDED = {"openral_sim.policies._nat_vla": "lerobot.policies.nat_vla"}


#: Third-party modules OpenRAL imports only when a policy loads, so no import of ours fails
#: when the resolver picked versions that do not work together.
_LAZY_THIRD_PARTY = ("lerobot.policies",)


def _superseded(name: str) -> bool:
    # Looked up on disk: find_spec("a.b.c") would import a.b.
    upstream = _SUPERSEDED.get(name)
    if upstream is None:
        return False
    top, *rest = upstream.split(".")
    spec = importlib.util.find_spec(top)
    roots = (spec.submodule_search_locations or []) if spec else []
    return any(Path(root, *rest).is_dir() for root in roots)


def installed_packages() -> list[str]:
    """The top-level ``openral_*`` packages of the installed ``openral-*`` distributions."""
    names = (d.metadata["Name"] for d in importlib.metadata.distributions())
    return sorted({n.replace("-", "_") for n in names if n and n.startswith("openral-")})


def check(package: str) -> tuple[list[str], list[str], int]:
    """Import ``package`` and all its submodules.

    Returns:
        The failures, the skipped optional modules, and how many modules were tried.
    """
    failures: list[str] = []
    skipped: list[str] = []
    pending = [package]
    tried = 0
    while pending:
        name = pending.pop()
        if name.endswith(".__main__") or _superseded(name):
            continue
        tried += 1
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            root = (exc.name or "").partition(".")[0]
            absent = root in _OPTIONAL and importlib.util.find_spec(root) is None
            (skipped if absent else failures).append(f"{name}: {exc}")
            continue
        except Exception as exc:  # reason: any import-time failure is what this looks for
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        pending += [
            i.name for i in pkgutil.iter_modules(getattr(module, "__path__", []), f"{name}.")
        ]
    return failures, skipped, tried


def main(argv: list[str] | None = None) -> int:
    """Check the named packages, or every installed one. Returns the exit code."""
    packages = (sys.argv[1:] if argv is None else argv) or installed_packages()
    if not packages:
        print("check_wheel_imports: no openral-* distribution is installed here")
        return 1
    repo = Path(__file__).resolve().parents[1]
    bad = False
    for package in packages:
        failures, skipped, tried = check(package)
        origin = Path(str(getattr(sys.modules.get(package), "__file__", None) or "/"))
        if origin.is_relative_to(repo):
            failures.append(f"{package} is imported from the checkout ({origin}), not from a wheel")
        print(f"{package}: {tried} modules, {len(failures)} failed, {len(skipped)} need an extra")
        for line in failures:
            print(f"  FAIL {line}")
        bad = bad or bool(failures)
    for name in _LAZY_THIRD_PARTY:
        if importlib.util.find_spec(name.partition(".")[0]) is None:
            continue
        try:
            importlib.import_module(name)
        except Exception as exc:  # reason: any import-time failure is what this looks for
            print(f"  FAIL {name}: {type(exc).__name__}: {str(exc)[:200]}")
            bad = True
    return int(bad)


if __name__ == "__main__":
    raise SystemExit(main())
