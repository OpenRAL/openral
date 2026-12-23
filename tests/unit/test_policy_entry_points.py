"""``POLICIES`` resolves ids from the ``openral.policies`` entry-point group.

This is how an installed package (OpenRAL Pro's WAM adapters) adds a policy
without open importing it. A real module on ``sys.path`` registers the real
``zero`` policy adapter through a real ``EntryPoint``. Only the entry-point
enumeration (installed-package metadata) is substituted, by
``tests/unit/fakes/fake_entry_points.py``.
"""

from __future__ import annotations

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
