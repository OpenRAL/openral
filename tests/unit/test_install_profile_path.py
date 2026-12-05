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


def _run(script: str, home: Path, args: str) -> str:
    fn = subprocess.run(
        ["sed", "-n", "/^add_to_profile() {/,/^}/p", str(ROOT / script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return subprocess.run(
        ["bash", "-c", f"{fn}\nadd_to_profile {args}"],
        env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout


@pytest.mark.parametrize("script", SCRIPTS)
def test_bash_profile_wins_over_profile(script: str, tmp_path: Path) -> None:
    """bash login shells read ~/.bash_profile and then never ~/.profile."""
    (tmp_path / ".bash_profile").write_text("# mine\n")
    assert _run(script, tmp_path, "/opt/x").strip() == str(tmp_path / ".bash_profile")
    assert 'export PATH="/opt/x:$PATH"' in (tmp_path / ".bash_profile").read_text()
    assert not (tmp_path / ".profile").exists()


@pytest.mark.parametrize("script", SCRIPTS)
def test_another_dir_is_added_and_a_repeat_is_silent(script: str, tmp_path: Path) -> None:
    assert _run(script, tmp_path, "/opt/a").strip() == str(tmp_path / ".profile")
    assert _run(script, tmp_path, "/opt/b").strip() == str(tmp_path / ".profile")
    assert _run(script, tmp_path, "/opt/b") == ""  # nothing written, nothing claimed
    text = (tmp_path / ".profile").read_text()
    assert 'export PATH="/opt/a:$PATH"' in text and 'export PATH="/opt/b:$PATH"' in text
