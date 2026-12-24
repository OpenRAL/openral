"""The release gate excuses an import only when the optional module is really absent."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools import check_wheel_imports  # noqa: E402


def test_an_installed_optional_module_that_lost_a_name_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new torch that drops a name we import must stop the release, not read as an extra."""
    package = tmp_path / "openral_wheel_probe"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "needs_extra.py").write_text("import absent_vendor_sdk\n")
    (package / "lost_name.py").write_text("from yaml import a_name_yaml_removed\n")
    (package / "lost_module.py").write_text("import yaml.a_module_yaml_removed\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(check_wheel_imports, "_OPTIONAL", frozenset({"absent_vendor_sdk", "yaml"}))
    failures, skipped, tried = check_wheel_imports.check("openral_wheel_probe")
    assert tried == 4
    assert [line.partition(":")[0] for line in skipped] == ["openral_wheel_probe.needs_extra"]
    assert sorted(line.partition(":")[0] for line in failures) == [
        "openral_wheel_probe.lost_module",
        "openral_wheel_probe.lost_name",
    ]
