"""A cached R1 Pro URDF is used only while the meshes it names are still there."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from openral_hal._behavior_r1pro_assets import BEHAVIOR_ASSETS_REVISION

pytest.importorskip("huggingface_hub")


def _ensure(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    # A process of its own: the hub client reads HF_HUB_OFFLINE and HF_HOME once, on import.
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from openral_hal._behavior_r1pro_assets import ensure_r1pro_urdf as f; print(f())",
        ],
        env={
            **os.environ,
            "OPENRAL_CACHE_DIR": str(tmp_path / "openral"),
            "HF_HOME": str(tmp_path / "hf"),
            "HF_HUB_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_a_cached_urdf_is_not_used_once_its_meshes_are_gone(tmp_path: Path) -> None:
    mesh = tmp_path / "base_link.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    derived = tmp_path / "openral/behavior_r1pro" / BEHAVIOR_ASSETS_REVISION[:12] / "r1pro.urdf"
    derived.parent.mkdir(parents=True)
    derived.write_text(
        '<robot name="r1pro"><link name="base_link"><visual><geometry>'
        f'<mesh filename="{mesh}"/></geometry></visual></link></robot>'
    )
    assert _ensure(tmp_path).stdout.strip() == str(derived)

    mesh.unlink()  # `hf cache rm`, or a CI cache that keeps only OPENRAL_CACHE_DIR
    gone = _ensure(tmp_path)
    assert gone.returncode != 0
    assert "Failed to fetch behavior-1k/omnigibson-robot-assets" in gone.stderr
