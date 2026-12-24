"""``resolve_asset("openarm:openamrobot_v2*")`` classifies a failed twin build.

A mesh clone that cannot be fetched is ``AssetFetchError`` (an offline host may skip on
it); any other build failure (a missing URDF, no ``mujoco``, an unwritable cache) is a
plain ``AssetRefError``. The fetch case points the
pinned clones at an empty local repository in a fresh cache, a real ``git`` failure.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from openral_core.assets import AssetFetchError, AssetRefError, resolve_asset

pytest.importorskip("mujoco")


@pytest.mark.parametrize("variant", ["openamrobot_v2", "openamrobot_v2_upstream"])
def test_an_unfetchable_mesh_clone_is_a_fetch_error(
    variant: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openral_hal import _openamrobot_platform_assets, _openarm_description_assets

    empty = tmp_path / "empty.git"
    subprocess.run(["git", "init", "-q", "--bare", str(empty)], check=True)
    monkeypatch.setenv("OPENRAL_CACHE_DIR", str(tmp_path / "cache"))
    for mod in (_openarm_description_assets, _openamrobot_platform_assets):
        monkeypatch.setattr(mod, "_REPO_URL", empty.as_uri())
    with pytest.raises(AssetFetchError, match=f"openarm:{variant}"):
        resolve_asset(f"openarm:{variant}", "mjcf")


def test_a_missing_urdf_is_a_broken_reference_not_a_fetch_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openral_hal import _openamrobot_v2_assets

    monkeypatch.setattr(
        _openamrobot_v2_assets, "OPENAMROBOT_V2_UPSTREAM_URDF", tmp_path / "missing.urdf"
    )
    with pytest.raises(AssetRefError, match="URDF not found") as info:
        resolve_asset("openarm:openamrobot_v2_upstream", "mjcf")
    assert not isinstance(info.value, AssetFetchError)


def test_an_unwritable_cache_is_a_broken_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    monkeypatch.setenv("OPENRAL_CACHE_DIR", str(blocker / "cache"))
    with pytest.raises(AssetRefError, match="openarm:openamrobot_v2_upstream") as info:
        resolve_asset("openarm:openamrobot_v2_upstream", "mjcf")
    assert not isinstance(info.value, AssetFetchError)


def test_a_missing_mujoco_is_a_broken_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setenv("OPENRAL_CACHE_DIR", str(tmp_path / "cache"))  # no cached MJCF
    monkeypatch.setitem(sys.modules, "mujoco", None)  # import mujoco raises ImportError
    with pytest.raises(AssetRefError, match="openarm:openamrobot_v2_upstream") as info:
        resolve_asset("openarm:openamrobot_v2_upstream", "mjcf")
    assert not isinstance(info.value, AssetFetchError)


def test_an_unfetchable_finger_clone_is_a_fetch_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openral_core.exceptions import ROSConfigError
    from openral_hal import _openamrobot_v2_assets

    empty = tmp_path / "empty.git"
    subprocess.run(["git", "init", "-q", "--bare", str(empty)], check=True)
    monkeypatch.setenv("OPENRAL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(_openamrobot_v2_assets, "_ENACTIC_URL", empty.as_uri())
    with pytest.raises(ROSConfigError, match="finger collision") as info:
        _openamrobot_v2_assets._enactic_collision_dir()
    # resolve_asset's openarm branch turns exactly this cause into AssetFetchError.
    assert isinstance(info.value.__cause__, AssetFetchError)
