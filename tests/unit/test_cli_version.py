"""``openral --version`` prints the bare version for the Pro launcher to parse."""

from __future__ import annotations

from importlib.metadata import version

from openral_cli.main import app
from typer.testing import CliRunner


def test_version_prints_the_cli_version() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == version("openral-cli")
    assert result.output == version("openral-cli") + "\n"
