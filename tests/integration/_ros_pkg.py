# SPDX-License-Identifier: Apache-2.0
"""The sourced ROS 2 overlay, as the live tests need it: what it has, and how to launch in it.

Pure-ament packages (an RMW, a vendor launch package) have no Python module to
``importorskip``, so they are resolved with ``ros2 pkg prefix``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Mapping
from pathlib import Path


def ros_pkg_available(name: str) -> bool:
    """Whether ``ros2 pkg prefix name`` resolves; False without a ``ros2`` CLI on PATH.

    Example:
        >>> ros_pkg_available("openral_no_such_package")
        False
    """
    if shutil.which("ros2") is None:
        return False
    result = subprocess.run(
        ["ros2", "pkg", "prefix", name], check=False, capture_output=True, text=True, timeout=10
    )
    return result.returncode == 0 and result.stdout.strip() != ""


def with_openral_venv(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` for a launch of an OpenRAL launch file, as ``openral deploy`` sets it.

    The nodes it starts run under the first ``python3`` on ``PATH``. In the robot image that is
    the system's, which has no ``structlog`` and no ``openral_core``. Start the launch itself with
    ``openral_cli.deploy_sim._ros2_argv_head()``: a bare ``ros2`` runs under the system's too.

    Example:
        >>> with_openral_venv({"PATH": "/bin"})["PATH"].endswith(":/bin")
        True
    """
    site = sysconfig.get_paths()["purelib"]

    def first(entry: str, name: str) -> str:
        return os.pathsep.join(filter(None, (entry, env.get(name, ""))))

    return {
        **env,
        "OPENRAL_VENV_SITE": site,
        "PYTHONPATH": first(site, "PYTHONPATH"),
        "PATH": first(str(Path(sys.executable).parent), "PATH"),
    }
