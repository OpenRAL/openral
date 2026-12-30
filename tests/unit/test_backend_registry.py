"""Unit tests for the runtime-backend / policy-attach-hook registry.

Coverage: ``resolve_runtime_backend`` — built-in names (``pytorch``,
``onnx``, ``null``) resolve to the real class; an unregistered name raises
``ROSConfigError`` naming ``openral-pro-trt``; a name registered under the
``openral.runtime_backends`` entry-point group resolves via the real
discovery path. ``maybe_attach_pro_hooks`` — no hook installed → ``False``
(debug log, no raise); a registered ``openral.policy_attach_hooks`` entry
point is invoked and its truthy/falsy return propagates. ``resolve_pro_module``
— absent → ``None``; a registered ``openral.pro_modules`` entry point returns
the real module; one pointing at a non-module raises ``ROSConfigError``.

Entry-point tests monkeypatch ``entry_points`` with real
``importlib.metadata.EntryPoint`` objects pointing at real, importable
targets — only "what's installed" is controlled (CLAUDE.md §1.11: no
mocks/stubs).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any

import pytest
from openral_core.exceptions import ROSConfigError, ROSRuntimeError, ROSSafetyViolation
from openral_rskill.backend_registry import (
    load_pro_module,
    maybe_attach_pro_hooks,
    require_pro_module,
    resolve_pro_module,
    resolve_runtime_backend,
)
from openral_rskill.quantization_gate import require_pro_for_dtype
from openral_rskill.runtime import NullRuntime
from openral_rskill.runtime_onnx import ONNXRuntime
from openral_rskill.runtime_pytorch import PyTorchRuntime

_LOG = "openral_rskill.backend_registry.log"


def _installed(group: str, name: str) -> bool:
    """True when the REAL (unpatched) entry-point group ships ``name``."""
    return any(ep.name == name for ep in entry_points(group=group))


# The two unpatched tests below assert the open-source-only shape of the
# environment. That holds in CI and on a plain checkout, but `openral-pro-trt`
# is installed on some dev boxes — there the assertions are not wrong, they are
# unobservable, so skip rather than fail (CLAUDE.md §1.11: an unavailable — or
# here, an unavoidably-present — dependency is a skip with a reason, never a
# faked result).
_PRO_TRT_BACKEND = pytest.mark.skipif(
    _installed("openral.runtime_backends", "tensorrt"),
    reason="openral-pro-trt is installed here; this test asserts the absent-backend branch",
)
_PRO_NVBUFSURFACE = pytest.mark.skipif(
    _installed("openral.pro_modules", "nvbufsurface"),
    reason="openral-pro-trt is installed here; this test asserts the absent-module branch",
)
_PRO_SMOLVLA_HOOK = pytest.mark.skipif(
    _installed("openral.policy_attach_hooks", "smolvla"),
    reason="openral-pro-trt is installed here; this test asserts the no-hook branch",
)


class TestResolveRuntimeBackendBuiltins:
    def test_pytorch(self) -> None:
        assert resolve_runtime_backend("pytorch") is PyTorchRuntime

    def test_onnx(self) -> None:
        assert resolve_runtime_backend("onnx") is ONNXRuntime

    def test_null(self) -> None:
        assert resolve_runtime_backend("null") is NullRuntime


class TestResolveRuntimeBackendMiss:
    def test_unregistered_name_raises_named_config_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No openral-pro-trt installed -> the miss path names it (CLAUDE.md §1.4)."""
        monkeypatch.setattr("openral_rskill.backend_registry.entry_points", lambda group: ())
        with pytest.raises(ROSConfigError, match="openral-pro-trt"):
            resolve_runtime_backend("tensorrt")

    @_PRO_TRT_BACKEND
    def test_real_environment_has_no_tensorrt_backend(self) -> None:
        """Without monkeypatching: a plain repo checkout has no openral-pro-trt
        installed, so the real, unpatched entry-point group is genuinely empty."""
        with pytest.raises(ROSConfigError, match="tensorrt"):
            resolve_runtime_backend("tensorrt")


class TestResolveRuntimeBackendEntryPoint:
    def test_registered_entry_point_resolves_real_class(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ep = EntryPoint(
            name="tensorrt",
            value="openral_rskill.runtime_pytorch:PyTorchRuntime",
            group="openral.runtime_backends",
        )
        monkeypatch.setattr(
            "openral_rskill.backend_registry.entry_points",
            lambda group: (ep,) if group == "openral.runtime_backends" else (),
        )
        assert resolve_runtime_backend("tensorrt") is PyTorchRuntime

    def test_builtin_wins_over_entry_point_of_same_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A malicious/misconfigured entry point can't shadow a built-in name."""
        ep = EntryPoint(
            name="pytorch",
            value="openral_rskill.runtime_onnx:ONNXRuntime",
            group="openral.runtime_backends",
        )
        monkeypatch.setattr(
            "openral_rskill.backend_registry.entry_points",
            lambda group: (ep,) if group == "openral.runtime_backends" else (),
        )
        assert resolve_runtime_backend("pytorch") is PyTorchRuntime


def _fake_attach_hook(skill: object, **kwargs: object) -> bool:
    """Stand-in policy-attach hook — exercises the real entry-point load path."""
    return kwargs.get("device") == "cuda:0"


class TestMaybeAttachProHooks:
    @_PRO_SMOLVLA_HOOK
    def test_no_hook_installed_returns_false(self) -> None:
        assert maybe_attach_pro_hooks("smolvla", NullRuntime()) is False

    def test_registered_hook_declines_returns_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ep = EntryPoint(
            name="smolvla",
            value=f"{__name__}:_fake_attach_hook",
            group="openral.policy_attach_hooks",
        )
        monkeypatch.setattr(
            "openral_rskill.backend_registry.entry_points",
            lambda group: (ep,) if group == "openral.policy_attach_hooks" else (),
        )
        assert maybe_attach_pro_hooks("smolvla", NullRuntime(), device="cpu") is False

    def test_registered_hook_attaches_returns_true(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ep = EntryPoint(
            name="smolvla",
            value=f"{__name__}:_fake_attach_hook",
            group="openral.policy_attach_hooks",
        )
        monkeypatch.setattr(
            "openral_rskill.backend_registry.entry_points",
            lambda group: (ep,) if group == "openral.policy_attach_hooks" else (),
        )
        assert maybe_attach_pro_hooks("smolvla", NullRuntime(), device="cuda:0") is True

    def test_hook_name_mismatch_falls_through_to_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A hook registered for 'act' does not answer a lookup for 'smolvla'."""
        ep = EntryPoint(
            name="act",
            value=f"{__name__}:_fake_attach_hook",
            group="openral.policy_attach_hooks",
        )
        monkeypatch.setattr(
            "openral_rskill.backend_registry.entry_points",
            lambda group: (ep,) if group == "openral.policy_attach_hooks" else (),
        )
        assert maybe_attach_pro_hooks("smolvla", NullRuntime(), device="cuda:0") is False

    def test_a_hook_that_does_not_import_counts_as_absent(
        self, monkeypatch: pytest.MonkeyPatch, events_of: Callable[[str], list[Any]]
    ) -> None:
        """A broken accelerator leaves the open policy running, and says so."""
        events = events_of(_LOG)
        ep = EntryPoint(
            name="smolvla",
            value="openral_no_such_module_xyz:attach",
            group="openral.policy_attach_hooks",
        )
        monkeypatch.setattr("openral_rskill.backend_registry.entry_points", lambda group: (ep,))
        assert maybe_attach_pro_hooks("smolvla", NullRuntime(), device="cpu") is False
        assert events[0]["event"] == "pro_hooks.load_failed"


def _register_pro_module(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    ep = EntryPoint(name=name, value=value, group="openral.pro_modules")
    monkeypatch.setattr(
        "openral_rskill.backend_registry.entry_points",
        lambda group: (ep,) if group == "openral.pro_modules" else (),
    )


class TestResolveProModule:
    @_PRO_NVBUFSURFACE
    def test_real_environment_has_no_nvbufsurface(self) -> None:
        """Unpatched: an open-only install resolves no Pro module."""
        assert resolve_pro_module("nvbufsurface") is None

    def test_registered_module_resolves(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _register_pro_module(monkeypatch, "nvbufsurface", "json")
        assert resolve_pro_module("nvbufsurface") is json

    def test_name_mismatch_is_absent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _register_pro_module(monkeypatch, "act_nvmm", "json")
        assert resolve_pro_module("nvbufsurface") is None

    def test_non_module_target_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An entry point naming an attribute, not a module, is a mis-registration."""
        _register_pro_module(monkeypatch, "nvbufsurface", "json:dumps")
        with pytest.raises(ROSConfigError, match="not a module"):
            resolve_pro_module("nvbufsurface")

    def test_import_error_propagates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A registered module whose import fails surfaces ImportError to the caller."""
        _register_pro_module(monkeypatch, "nvbufsurface", "openral_no_such_module_xyz")
        with pytest.raises(ImportError):
            resolve_pro_module("nvbufsurface")


def _broken_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raises: str) -> str:
    """A real module on ``sys.path`` whose import raises ``raises``."""
    name = f"broken_pro_{tmp_path.name}"
    (tmp_path / f"{name}.py").write_text(
        f"from openral_core.exceptions import *\nraise {raises}\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    return name


class TestLoadProModule:
    """The variant for callers whose open path works without Pro."""

    def test_absent_and_present(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _register_pro_module(monkeypatch, "nvbufsurface", "json")
        assert load_pro_module("nvbufsurface") == (json, "")
        assert load_pro_module("act_nvmm") == (None, "not installed")

    @pytest.mark.parametrize(
        "raises",
        [
            "ImportError('libcuda.so.1')",
            "OSError('undefined symbol')",
            "ROSConfigError('no licence')",
        ],
    )
    def test_a_broken_or_refusing_module_is_unavailable_and_loud(
        self,
        raises: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        events_of: Callable[[str], list[Any]],
    ) -> None:
        events = events_of(_LOG)
        _register_pro_module(
            monkeypatch, "nvbufsurface", _broken_module(tmp_path, monkeypatch, raises)
        )
        module, reason = load_pro_module("nvbufsurface")
        assert module is None
        assert reason.startswith("installed but unusable")
        assert [e["event"] for e in events] == ["pro_module.unusable"]

    def test_a_broken_module_is_imported_and_logged_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        events_of: Callable[[str], list[Any]],
    ) -> None:
        """Per camera frame, a second import and error line would drown the log."""
        events = events_of(_LOG)
        name = _broken_module(tmp_path, monkeypatch, "OSError('undefined symbol')")
        source = tmp_path / f"{name}.py"
        source.write_text("print('IMPORTED')\n" + source.read_text(encoding="utf-8"))
        _register_pro_module(monkeypatch, "nvbufsurface", name)
        reasons = {load_pro_module("nvbufsurface")[1] for _ in range(3)}
        assert reasons == {"installed but unusable (OSError: undefined symbol)"}
        with pytest.raises(OSError, match="undefined symbol"):
            resolve_pro_module("nvbufsurface")
        with pytest.raises(ROSRuntimeError, match=r"camera needs .*undefined symbol"):
            require_pro_module("nvbufsurface", what="camera")
        assert capsys.readouterr().out.count("IMPORTED") == 1
        assert [e["event"] for e in events] == ["pro_module.unusable"]

    def test_a_refused_sub_16_bit_load_reports_the_broken_module_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        events_of: Callable[[str], list[Any]],
    ) -> None:
        events = events_of(_LOG)
        name = _broken_module(tmp_path, monkeypatch, "ImportError('libcuda.so.1')")
        _register_pro_module(monkeypatch, "quantization", name)
        with pytest.raises(ROSConfigError, match=r"libcuda\.so\.1"):
            require_pro_for_dtype("nf4", what="smolvla")
        assert [e["event"] for e in events] == ["pro_module.unusable"]

    def test_a_safety_violation_is_never_swallowed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        broken = _broken_module(tmp_path, monkeypatch, "ROSSafetyViolation('stop')")
        _register_pro_module(monkeypatch, "nvbufsurface", broken)
        with pytest.raises(ROSSafetyViolation):
            load_pro_module("nvbufsurface")

    def test_a_refusal_that_may_end_is_asked_again_and_logged_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        events_of: Callable[[str], list[Any]],
    ) -> None:
        """A robot that boots before its network got a no that lasted until a restart."""
        events = events_of(_LOG)
        name, network = f"asks_{tmp_path.name}", tmp_path / "network"
        asked = tmp_path / "asked"
        (tmp_path / f"{name}.py").write_text(
            "from pathlib import Path\n"
            f"with open({str(asked)!r}, 'a') as f:\n    f.write('x')\n"
            "class Refused(ImportError):\n    temporary = True\n"
            f"if not Path({str(network)!r}).exists():\n    raise Refused('no network')\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        _register_pro_module(monkeypatch, "quantization", name)
        for _ in range(2):
            assert load_pro_module("quantization") == (
                None,
                "installed but unusable (Refused: no network)",
            )
        assert [e["event"] for e in events] == ["pro_module.unusable"]
        assert asked.read_text() == "x"  # each question may wait for a network timeout
        network.touch()
        assert load_pro_module("quantization")[0] is None
        monkeypatch.setattr("openral_rskill.backend_registry._ASK_AGAIN_S", 0.0)
        assert load_pro_module("quantization")[1] == ""
