"""The launch's switch for the safety kernel's contact escape (#847, a proposal).

The kernel enforces the rule and its caps itself (``cpp/openral_safety_kernel/test/
test_lifecycle_kernel.cpp``); this pins the launch half: off unless
``OPENRAL_CONTACT_ESCAPE=1``, on for sim, refused off sim. The real launch file.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Protocol

import pytest
from openral_core.exceptions import ROSConfigError

_LAUNCH = (
    Path(__file__).resolve().parents[2] / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"
)


class _LaunchModule(Protocol):
    """The slice of ``deploy_e2e.launch.py`` these tests read."""

    def _contact_escape_kernel_params(self, hal_mode: str) -> dict[str, object]: ...


@pytest.fixture(scope="module")
def launch_module() -> _LaunchModule:
    """The real launch file, loaded by path: it is not an importable package."""
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_contact_escape", _LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_contact_escape"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("value", [None, "", "0", "true"])
def test_without_the_switch_no_kernel_param_is_added(
    launch_module: _LaunchModule, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("OPENRAL_CONTACT_ESCAPE", raising=False)
    else:
        monkeypatch.setenv("OPENRAL_CONTACT_ESCAPE", value)
    assert launch_module._contact_escape_kernel_params("sim") == {}
    assert launch_module._contact_escape_kernel_params("real") == {}


def test_the_switch_enables_the_rule_on_sim(
    launch_module: _LaunchModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENRAL_CONTACT_ESCAPE", "1")
    assert launch_module._contact_escape_kernel_params("sim") == {"contact_escape_enabled": True}


@pytest.mark.parametrize("mode", ["real", "", "SIM"])
def test_the_switch_is_refused_off_sim(
    launch_module: _LaunchModule, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setenv("OPENRAL_CONTACT_ESCAPE", "1")
    with pytest.raises(ROSConfigError, match="sim-only"):
        launch_module._contact_escape_kernel_params(mode)
