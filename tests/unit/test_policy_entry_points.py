"""``POLICIES`` resolves ids from the ``openral.policies`` entry-point group.

This is how an installed package (OpenRAL Pro's WAM adapters) adds a policy
without open importing it. A real module on ``sys.path`` registers the real
``zero`` policy adapter through a real ``EntryPoint``. Only the entry-point
enumeration (installed-package metadata) is substituted, by
``tests/unit/fakes/fake_entry_points.py``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from importlib.metadata import EntryPoint
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from openral_core import VLASpec
from openral_core.exceptions import ROSConfigError, ROSSafetyViolation
from openral_sim import policy_deps, registry
from openral_sim.policies import mock
from openral_sim.policy import PolicyAdapter

from tests.unit.fakes.fake_entry_points import install_policy_entry_point


def test_unknown_policy_id_loads_entry_points_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fresh: registry._Registry[PolicyAdapter] = registry._Registry(
        "policy", entry_point_group="openral.policies"
    )
    monkeypatch.setattr(registry, "POLICIES", fresh)
    calls = install_policy_entry_point(tmp_path, monkeypatch, registry, "fake_wam")

    spec = VLASpec(id="fake_wam", weights_uri="hf://none/none", extra={"action_dim": 7})
    env_cfg = SimpleNamespace(vla=spec, scene=SimpleNamespace(backend_options={}))
    adapter = fresh.get("fake_wam")(env_cfg)
    adapter.reset()
    np.testing.assert_array_equal(adapter.step({}, "pick"), np.zeros(7, np.float32))
    assert "fake_wam" in fresh
    with pytest.raises(ROSConfigError, match="unknown policy id 'nope'"):
        fresh.get("nope")
    assert calls == ["openral.policies"]


def test_an_installed_exact_id_wins_over_a_builtin_family_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fresh: registry._Registry[PolicyAdapter] = registry._Registry(
        "policy", entry_point_group="openral.policies"
    )
    fresh.register("zero")(mock._build_random_policy)  # the built-in family prefix
    monkeypatch.setattr(registry, "POLICIES", fresh)
    install_policy_entry_point(tmp_path, monkeypatch, registry, "zero/wam")

    assert fresh.get("zero/wam") is mock._build_zero_policy
    assert fresh.get("zero/other") is mock._build_random_policy


def _plugin_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stem: str, body: str) -> str:
    """A real module on ``sys.path``; returns its name."""
    name = f"{stem}_{tmp_path.name}"
    (tmp_path / f"{name}.py").write_text(
        "from openral_core.exceptions import ROSSafetyViolation\n"
        "from openral_sim.policies import mock\n"
        f"from openral_sim.registry import POLICIES\n{body}\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


def _with_plugins(
    monkeypatch: pytest.MonkeyPatch, **plugins: str
) -> registry._Registry[PolicyAdapter]:
    """A fresh ``POLICIES`` with the built-in ``zero`` and ``plugins`` (entry point -> module)."""
    fresh: registry._Registry[PolicyAdapter] = registry._Registry(
        "policy", entry_point_group="openral.policies"
    )
    fresh.register("zero")(mock._build_random_policy)
    eps = tuple(EntryPoint(name=n, value=m, group="openral.policies") for n, m in plugins.items())
    monkeypatch.setattr(registry, "entry_points", lambda group: eps)
    monkeypatch.setattr(registry, "POLICIES", fresh)
    monkeypatch.setattr(policy_deps, "POLICIES", fresh)
    return fresh


def test_a_broken_plugin_named_otherwise_never_hands_its_id_to_the_builtin_family(
    monkeypatch: pytest.MonkeyPatch, events_of: Callable[[str], list[Any]]
) -> None:
    """One plugin module may register any ids, so its entry-point name proves nothing."""
    events = events_of("openral_sim.registry._log")
    fresh = _with_plugins(monkeypatch, openral_pro_wam="openral_no_such_module_xyz")
    for _ in range(3):
        with pytest.raises(ROSConfigError, match="'openral_pro_wam' did not load"):
            fresh.get("zero/wam")
    assert fresh.get("zero") is mock._build_random_policy  # an exact built-in id still runs
    assert [e["event"] for e in events] == ["registry.plugin_unusable"]


def test_a_plugin_that_fails_half_way_leaves_no_policy_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = "POLICIES.register('zero/wam')(mock._build_zero_policy)\nraise OSError('no libtrt')"
    fresh = _with_plugins(monkeypatch, wam=_plugin_module(tmp_path, monkeypatch, "half", body))
    with pytest.raises(ROSConfigError, match="no libtrt"):
        fresh.get("zero/wam")
    assert fresh.names() == ["zero"]


def test_a_safety_violation_is_met_again_and_never_answered_by_a_builtin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = "POLICIES.register('zero/x')(mock._build_zero_policy)\nraise ROSSafetyViolation('stop')"
    fresh = _with_plugins(monkeypatch, wam=_plugin_module(tmp_path, monkeypatch, "stop", body))
    for _ in range(2):
        with pytest.raises(ROSSafetyViolation):
            fresh.get("zero/wam")


def test_a_skill_of_a_broken_plugin_is_not_offered_and_the_hint_names_the_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_plugins(monkeypatch, openwam_alpha="openral_no_such_module_xyz")
    ok, reason = policy_deps.can_import_policy_family("openwam_alpha")
    assert not ok
    assert "'openwam_alpha' did not load (ModuleNotFoundError" in str(reason)
    hint = policy_deps.model_family_install_hint("openwam_alpha")
    assert "did not load" in hint
    assert "uv extras" not in hint
    skill = SimpleNamespace(name="wam", model_family="openwam_alpha")
    wrapper = SimpleNamespace(name="nav", model_family=None)  # a wrapped-ROS skill has none
    assert policy_deps.filter_importable_manifests([skill, wrapper]) == [wrapper]


def test_a_broken_plugin_hides_nothing_and_never_falls_back_to_the_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fresh: registry._Registry[PolicyAdapter] = registry._Registry(
        "policy", entry_point_group="openral.policies"
    )
    fresh.register("zero")(mock._build_random_policy)
    monkeypatch.setattr(registry, "POLICIES", fresh)
    install_policy_entry_point(tmp_path, monkeypatch, registry, "fake_wam")
    healthy = EntryPoint(
        name="fake_wam", value=f"fake_wam_{tmp_path.name}", group="openral.policies"
    )
    broken = EntryPoint(
        name="zero/wam", value="openral_no_such_module_xyz", group="openral.policies"
    )
    monkeypatch.setattr(registry, "entry_points", lambda group: (broken, healthy))

    assert fresh.get("fake_wam") is mock._build_zero_policy  # listed after the broken one
    for _ in range(2):  # the second lookup gives the same answer as the first
        with pytest.raises(ROSConfigError, match=r"'zero/wam' did not load \(ModuleNotFound"):
            fresh.get("zero/wam")
    assert "zero/wam" not in fresh


def test_a_failing_plugin_does_not_take_another_plugins_ids_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python does not run a finished module again, so its ids would never come back."""
    healthy = _plugin_module(
        tmp_path, monkeypatch, "healthy", "POLICIES.register('zero/b')(mock._build_zero_policy)"
    )
    body = (
        f"import {healthy}\n"
        "POLICIES.register('zero/a')(mock._build_zero_policy)\nraise OSError('no libtrt')"
    )
    broken = _plugin_module(tmp_path, monkeypatch, "broken", body)
    fresh = _with_plugins(monkeypatch, a=broken, b=healthy)
    assert fresh.get("zero/b") is mock._build_zero_policy
    with pytest.raises(ROSConfigError, match="no libtrt"):
        fresh.get("zero/a")
    assert fresh.names() == ["zero", "zero/b"]


def test_what_a_plugin_imported_is_refused_while_its_safety_violation_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _plugin_module(
        tmp_path, monkeypatch, "helper", "POLICIES.register('zero/x')(mock._build_zero_policy)"
    )
    body = f"import {helper}\nraise ROSSafetyViolation('stop')"
    fresh = _with_plugins(monkeypatch, wam=_plugin_module(tmp_path, monkeypatch, "stop", body))
    for _ in range(3):
        with pytest.raises(ROSSafetyViolation):
            fresh.get("zero/x")


def _slow_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[registry._Registry[PolicyAdapter], threading.Event, threading.Thread]:
    """A plugin whose import another thread has started and that waits for the event."""
    gate = _plugin_module(
        tmp_path,
        monkeypatch,
        "gate",
        "import threading\nstarted, go = threading.Event(), threading.Event()",
    )
    body = (
        f"import {gate} as gate\ngate.started.set()\nassert gate.go.wait(30)\n"
        "POLICIES.register('zero/wam')(mock._build_zero_policy)"
    )
    fresh = _with_plugins(monkeypatch, wam=_plugin_module(tmp_path, monkeypatch, "slow", body))
    events = __import__(gate)
    first = threading.Thread(target=fresh.get, args=("zero/wam",))
    first.start()
    assert events.started.wait(30)
    return fresh, events.go, first


def test_a_lookup_waits_for_a_plugin_another_thread_is_importing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fresh, go, first = _slow_plugin(tmp_path, monkeypatch)
    found: list[object] = []
    second = threading.Thread(target=lambda: found.append(fresh.get("zero/wam")))
    second.start()
    second.join(0.3)
    early = list(found)
    go.set()
    first.join(30)
    second.join(30)
    assert early == []
    assert found == [mock._build_zero_policy]


def test_a_lookup_that_waited_too_long_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two threads that wait for each other's import would otherwise hang the process."""
    fresh, go, first = _slow_plugin(tmp_path, monkeypatch)
    monkeypatch.setattr(registry, "_PLUGIN_WAIT_S", 0.05, raising=False)
    try:
        with pytest.raises(ROSConfigError, match=r"\['wam'\] were still being imported"):
            fresh.get("zero/wam")
        assert fresh.get("zero") is mock._build_random_policy  # needs no plugin
    finally:
        go.set()
        first.join(30)


def test_a_plugin_that_looks_up_its_own_id_too_early_gets_no_other_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fresh = _with_plugins(
        monkeypatch,
        wam=_plugin_module(tmp_path, monkeypatch, "early", "POLICIES.get('zero/wam')"),
    )
    with pytest.raises(ROSConfigError, match="plugin 'wam' is being imported"):
        fresh.get("zero/wam")


@pytest.mark.parametrize("refusal", ["RuntimeError('licence refused')", "SystemExit(1)"])
def test_a_plugin_that_refuses_to_load_takes_its_helpers_ids_with_it(
    refusal: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _plugin_module(
        tmp_path, monkeypatch, "models", "POLICIES.register('zero/x')(mock._build_zero_policy)"
    )
    body = f"import {helper}\nraise {refusal}"
    healthy = "POLICIES.register('zero/b')(mock._build_zero_policy)"
    fresh = _with_plugins(
        monkeypatch,
        wam=_plugin_module(tmp_path, monkeypatch, "main", body),
        healthy=_plugin_module(tmp_path, monkeypatch, "healthy", healthy),
    )
    for _ in range(2):  # never usable, and never the built-in ``zero`` instead
        with pytest.raises(ROSConfigError, match=r"licence refused|SystemExit: 1"):
            fresh.get("zero/x")
    assert fresh.names() == ["zero", "zero/b"]  # one that ends the program hides no other


@pytest.mark.parametrize("how", ["from . import models", "from .models import mock"])
@pytest.mark.parametrize("order", ["refusing first", "healthy first", "refusing imports healthy"])
def test_a_helper_shared_with_a_healthy_plugin_is_loaded_again_for_it(
    order: str, how: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = f"shared_{tmp_path.name}"
    (tmp_path / package).mkdir()
    head = "from openral_sim.policies import mock\nfrom openral_sim.registry import POLICIES\n"
    neighbour = "from . import healthy\n" if order == "refusing imports healthy" else ""
    for name, body in {
        "__init__": "",
        "models": "POLICIES.register('zero/x')(mock._build_zero_policy)",
        "middle": how,  # the healthy plugin needs the helper only through this one
        "healthy": "from . import middle\nPOLICIES.register('zero/b')(mock._build_zero_policy)",
        "main": f"from . import models\n{neighbour}raise RuntimeError('licence refused')",
    }.items():
        (tmp_path / package / f"{name}.py").write_text(head + body + "\n" if body else "")
    monkeypatch.syspath_prepend(str(tmp_path))
    plugins = [("a", f"{package}.main"), ("b", f"{package}.healthy")]
    fresh = _with_plugins(
        monkeypatch, **dict(reversed(plugins) if order == "healthy first" else plugins)
    )
    assert fresh.get("zero/b") is mock._build_zero_policy
    if order == "refusing imports healthy":  # ``middle`` is loaded and does not run again
        with pytest.raises(ROSConfigError, match="licence refused"):
            fresh.get("zero/x")
    else:
        assert fresh.get("zero/x") is mock._build_zero_policy
    with pytest.raises(ROSConfigError, match="licence refused"):
        fresh.get("zero/y")


def test_two_packages_that_share_an_entry_point_name_fail_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error was kept by name: the healthy one waited for the other, or cleared its error."""
    bad = "class Refused(ImportError):\n    temporary = {}\nraise Refused('no network')"
    for temporary in (True, False):
        fresh = _with_plugins(monkeypatch)
        modules = [
            _plugin_module(tmp_path, monkeypatch, f"bad_{temporary}", bad.format(temporary)),
            _plugin_module(
                tmp_path, monkeypatch, f"good_{temporary}",
                "POLICIES.register('zero/b')(mock._build_zero_policy)",
            ),
        ]  # fmt: skip
        eps = tuple(EntryPoint("wam", m, "openral.policies") for m in modules)
        monkeypatch.setattr(registry, "entry_points", lambda group, eps=eps: eps)
        assert fresh.get("zero/b") is mock._build_zero_policy
        with pytest.raises(ROSConfigError, match=r"'wam' did not load .*no network"):
            fresh.get("zero/wam")  # not the built-in ``zero``


def test_a_plugin_that_refuses_for_now_is_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, events_of: Callable[[str], list[Any]]
) -> None:
    events = events_of("openral_sim.registry._log")
    network, asked = tmp_path / "network", tmp_path / "asked"
    body = (
        "from pathlib import Path\n"
        f"with open({str(asked)!r}, 'a') as f:\n    f.write('x')\n"
        "class Refused(ImportError):\n    temporary = True\n"
        f"if not Path({str(network)!r}).exists():\n    raise Refused('no network')\n"
        "POLICIES.register('zero/wam')(mock._build_zero_policy)"
    )
    fresh = _with_plugins(monkeypatch, wam=_plugin_module(tmp_path, monkeypatch, "asks", body))
    for _ in range(2):
        with pytest.raises(ROSConfigError, match=r"'wam' did not load .*no network"):
            fresh.get("zero/wam")
    assert [e["event"] for e in events] == ["registry.plugin_unusable"]
    assert asked.read_text() == "x"  # each question may wait for a network timeout
    network.touch()
    with pytest.raises(ROSConfigError, match="no network"):
        fresh.get("zero/wam")
    monkeypatch.setattr("openral_sim.registry._ASK_AGAIN_S", 0.0)
    assert fresh.get("zero/wam") is mock._build_zero_policy
    assert fresh.plugin_error("zero/wam") is None
