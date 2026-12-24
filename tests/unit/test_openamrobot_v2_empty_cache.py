"""The OpenAMRobot 2.0 twins build from an empty asset cache, within a time limit.

A populated cache hides the whole fetch path: the import of the clone helper, its lock and
the clone itself. Here every pinned mesh clone comes from a local git repository instead of
GitHub (the network boundary). The URDFs, the clone helper, git and MuJoCo are real; the
meshes are small boxes under the names the URDFs ask for, because the real ones need the
network. The build runs in a process of its own, so one that waits forever fails the test.
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from openral_hal import _openamrobot_platform_assets as platform_assets
from openral_hal import _openamrobot_v2_assets as assets

pytest.importorskip("mujoco")
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")

_BUILD = """
import sys
from openral_hal import _openamrobot_platform_assets as platform
from openral_hal import _openamrobot_v2_assets as twin
from openral_hal import _openarm_description_assets as arm
arm._REPO_URL, arm._PINNED_SHA = sys.argv[1:3]
platform._REPO_URL, platform._PINNED_SHA = sys.argv[3:5]
twin._ENACTIC_URL, twin._ENACTIC_SHA = sys.argv[5:7]
import mujoco
for build in (twin.ensure_openamrobot_v2_mjcf, twin.ensure_openamrobot_v2_upstream_mjcf):
    model = mujoco.MjModel.from_xml_path(build())
    fingers = [model.body(f"openarm_{s}_{link}").id for s in ("left", "right")
               for link in ("ee_link1", "ee_link2")]
    print(*[sum(model.geom_contype[model.geom_bodyid == b] != 0) for b in fingers])
"""


def _box_stl(half: float = 0.01) -> bytes:
    """A binary STL cube of side ``2 * half`` m."""
    v = [(x * half, y * half, z * half) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    body = b"".join(struct.pack("<12fH", 0.0, 0.0, 0.0, *v[a], *v[b], *v[c], 0) for a, b, c in tris)
    return bytes(80) + struct.pack("<I", len(tris)) + body


def _repo(path: Path, files: dict[str, bytes]) -> tuple[str, str]:
    """``(url, commit)`` of a one-commit repository holding ``files``."""
    for name, data in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_bytes(data)

    def git(*args: str) -> str:
        ident = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
        argv = ["git", "-C", str(path), *ident, "-c", "commit.gpgsign=false", *args]
        return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("config", "uploadpack.allowAnySHA1InWant", "true")
    git("add", "-A")
    git("commit", "-q", "-m", "meshes")
    return path.as_uri(), git("rev-parse", "HEAD")


def test_both_twins_build_from_an_empty_cache_in_time(tmp_path: Path) -> None:
    stl = _box_stl()
    meshes: dict[str, dict[str, bytes]] = {"openarm_description": {"package.xml": b"<package/>"}}
    for urdf in (assets.OPENAMROBOT_V2_URDF, assets.OPENAMROBOT_V2_UPSTREAM_URDF):
        for package, name in re.findall(r'filename="package://([^/]+)/([^"]+)"', urdf.read_text()):
            stem = name.replace("/visual/", "/collision/") if name.endswith(".dae") else name
            meshes.setdefault(package, {})[str(Path(stem).with_suffix(".stl"))] = stl
    assert set(meshes) == {"openarm_description", "openamrobot_description"}
    arm = _repo(tmp_path / "arm", meshes["openarm_description"])
    prefix = platform_assets._PACKAGE_REL
    platform = _repo(
        tmp_path / "platform",
        {f"{prefix}/{k}": v for k, v in meshes["openamrobot_description"].items()}
        | {f"{prefix}/package.xml": b"<package/>"},
    )
    parts = {
        f"v2/assets/collision/{stem}_part_{i:02d}{suffix}.stl": stl
        for _, stem in assets._FINGER_LINKS
        for i in range(assets._FINGER_PARTS)
        for suffix in ("", "_left")
    }
    fingers = _repo(tmp_path / "fingers", parts)

    run = subprocess.run(
        [sys.executable, "-c", _BUILD, *arm, *platform, *fingers],
        env={**os.environ, "OPENRAL_CACHE_DIR": str(tmp_path / "cache")},
        capture_output=True,
        text=True,
        timeout=120,  # a few seconds; a lock taken twice never returns
        check=False,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.split() == [str(assets._FINGER_PARTS)] * 8  # 4 fingers of 2 robots


def test_an_incomplete_copy_of_the_finger_meshes_is_fetched_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copy that stopped half way must not look complete because its last part is there."""
    names = [
        f"v2/assets/collision/{stem}_part_{i:02d}{suffix}.stl"
        for _, stem in assets._FINGER_LINKS
        for i in range(assets._FINGER_PARTS)
        for suffix in ("", "_left")
    ]
    url, sha = _repo(tmp_path / "fingers", dict.fromkeys(names, _box_stl()))
    monkeypatch.setattr(assets, "_ENACTIC_URL", url)
    monkeypatch.setattr(assets, "_ENACTIC_SHA", sha)
    monkeypatch.setenv("OPENRAL_CACHE_DIR", str(tmp_path / "cache"))
    cached = tmp_path / "cache" / "openarm_mujoco" / sha
    last = cached / "v2/assets/collision/finger_outer_part_03_left.stl"
    last.parent.mkdir(parents=True)
    last.write_bytes(_box_stl())
    assert assets._enactic_collision_dir() == last.parent
    assert all((cached / name).is_file() for name in names)
