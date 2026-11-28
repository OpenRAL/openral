"""Installers put the tool dir in ~/.profile so `ssh host bash -lc 'openral ...'` works."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = [
    "scripts/install.sh",
    "python/cli/src/openral_cli/bootstrap/bootstrap_ubuntu.sh",
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_add_to_profile_is_written_once(script: str, tmp_path: Path) -> None:
    fn = subprocess.run(
        ["sed", "-n", "/^add_to_profile() {/,/^}/p", str(ROOT / script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert fn, f"add_to_profile not defined in {script}"
    d = "/opt/tool/bin"
    for _ in range(2):
        subprocess.run(
            ["bash", "-c", f'{fn}\nadd_to_profile "{d}"'],
            env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
            check=True,
        )
    lines = (tmp_path / ".profile").read_text().splitlines()
    assert lines.count("# openral: PATH") == 1
    assert lines.count(f'export PATH="{d}:$PATH"') == 1


@pytest.mark.parametrize("script", SCRIPTS)
def test_add_to_profile_explicit_file(script: str, tmp_path: Path) -> None:
    fn = subprocess.run(
        ["sed", "-n", "/^add_to_profile() {/,/^}/p", str(ROOT / script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    target = tmp_path / ".zprofile"
    for _ in range(2):
        subprocess.run(
            ["bash", "-c", f'{fn}\nadd_to_profile /opt/x "{target}"'],
            env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
            check=True,
        )
    assert target.read_text().count("# openral: PATH") == 1
    assert not (tmp_path / ".profile").exists()
