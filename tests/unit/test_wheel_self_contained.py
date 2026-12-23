"""The wheels work without the repository: no checkout file is read at import."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


def test_openral_hal_imports_without_a_checkout(tmp_path: Path) -> None:
    """The real package copied out of the repository, as a wheel install lays it out."""
    shutil.copytree(REPO / "python/hal/src/openral_hal", tmp_path / "openral_hal")
    code = f"""
import openral_hal, openral_hal.panda_mobile as pm
from openral_core.exceptions import ROSConfigError
assert openral_hal.__file__.startswith({str(tmp_path)!r}), openral_hal.__file__
try:
    pm.PANDA_MOBILE_DESCRIPTION
except ROSConfigError as exc:
    print("ROSConfigError:", exc)
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])}
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert "ships with the OpenRAL repository" in run.stdout


def test_the_panda_mobile_constants_still_import_from_a_checkout() -> None:
    from openral_core import RobotDescription
    from openral_hal import PANDA_MOBILE_BASE_JOINT_NAMES, PANDA_MOBILE_JOINT_NAMES
    from openral_hal.panda_mobile import PANDA_MOBILE_DESCRIPTION, PandaMobileHAL

    on_disk = RobotDescription.from_yaml(str(REPO / "robots/panda_mobile/robot.yaml"))
    assert on_disk == PANDA_MOBILE_DESCRIPTION
    assert PandaMobileHAL().description == PANDA_MOBILE_DESCRIPTION
    assert PANDA_MOBILE_JOINT_NAMES[:3] == PANDA_MOBILE_BASE_JOINT_NAMES
    assert len(PANDA_MOBILE_JOINT_NAMES) == 11
