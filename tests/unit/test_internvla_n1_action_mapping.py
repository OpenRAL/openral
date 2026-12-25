"""Unit tests for the InternVLA-N1 nav adapter — twist mapping + adapter logic.

No model, no sidecar process: the pure discrete-action→twist mapping is tested
directly, and the adapter is driven against a fake in-process ZMQ client
(sidecar is a process/network boundary, so a fake here is the sanctioned double
under CLAUDE.md §1.11 — not a mock of OpenRAL logic).
"""

from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """No Hub call. huggingface_hub reads HF_HUB_OFFLINE once, at import: set its constant."""
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)


def _load_server_module() -> Any:
    """Import tools/_internvla_n1_server.py by path (not a package)."""
    path = _REPO_ROOT / "tools" / "_internvla_n1_server.py"
    spec = importlib.util.spec_from_file_location("_internvla_n1_server", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_FWD = 0.25
_TURN = math.radians(15.0)


@pytest.fixture(autouse=True)
def _hub_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """No Hub access, whatever ran before, and nothing left offline after.

    ``HF_HUB_OFFLINE`` is read once, when ``huggingface_hub`` is imported: setting the
    variable does nothing if an earlier test imported it, and otherwise outlives the test.
    """
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)


@pytest.mark.parametrize(
    ("actions", "expected"),
    [
        ([1], (_FWD, 0.0, False)),  # forward
        ([2], (0.0, _TURN, False)),  # turn-left → +yaw
        ([3], (0.0, -_TURN, False)),  # turn-right → -yaw
        ([0], (0.0, 0.0, True)),  # STOP latches, zero twist
        ([1, 0], (0.0, 0.0, True)),  # STOP anywhere → stop
        ([5], (0.0, 0.0, False)),  # look-down → no base motion
        ([], (0.0, 0.0, False)),  # empty plan → hold
    ],
)
def test_discrete_action_to_twist(actions: list[int], expected: tuple[float, float, bool]) -> None:
    srv = _load_server_module()
    got = srv.discrete_action_to_twist(actions, forward_mps=_FWD, turn_radps=_TURN)
    assert got[0] == pytest.approx(expected[0])
    assert got[1] == pytest.approx(expected[1])
    assert got[2] is expected[2]


class _FakeClient:
    """In-process stand-in for SidecarClient — records calls, scripts replies."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self._replies = replies
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def call(self, endpoint: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((endpoint, data))
        if endpoint == "step":
            return self._replies.pop(0)
        return {"ok": True}

    def require(self, reply: dict[str, Any], key: str) -> Any:
        return reply[key]

    def close(self) -> None:
        pass


def _make_adapter(client: _FakeClient) -> Any:
    import sys

    for p in (_REPO_ROOT / "python").glob("*/src"):
        sys.path.insert(0, str(p))
    from openral_sim.policies.internvla_n1 import _InternVLAN1Adapter

    return _InternVLAN1Adapter(
        spec=None,  # type: ignore[arg-type]  # reason: action mapping never reads the spec
        device="cuda",
        _client=client,  # type: ignore[arg-type]  # reason: in-process fake at the sidecar boundary
        _camera_key="camera1",
    )


def _obs() -> dict[str, Any]:
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    return {"images": {"camera1": rgb}}


def test_adapter_maps_twist_into_body_twist_row() -> None:
    client = _FakeClient([{"twist": [0.25, -0.1], "stop": False}])
    adapter = _make_adapter(client)
    action = adapter.step(_obs(), "go to the kitchen")
    assert action.shape == (6,)
    assert action[0] == pytest.approx(0.25)  # forward → vx
    assert action[5] == pytest.approx(-0.1)  # yaw → wz
    assert action[1] == action[2] == action[3] == action[4] == 0.0


def test_adapter_latches_stop_and_returns_zero_thereafter() -> None:
    client = _FakeClient([{"twist": [0.0, 0.0], "stop": True}])
    adapter = _make_adapter(client)
    first = adapter.step(_obs(), "go to the kitchen")
    assert np.all(first == 0.0)
    # After STOP the adapter must NOT call the sidecar again — the base holds.
    second = adapter.step(_obs(), "go to the kitchen")
    assert np.all(second == 0.0)
    step_calls = [c for c in client.calls if c[0] == "step"]
    assert len(step_calls) == 1  # only the first step hit the model


def test_adapter_reset_clears_stop_latch() -> None:
    client = _FakeClient([{"twist": [0.0, 0.0], "stop": True}])
    adapter = _make_adapter(client)
    adapter.step(_obs(), "go")
    adapter.reset()
    assert adapter._stopped is False


def test_adapter_requires_the_rgb_camera_slot() -> None:
    from openral_core.exceptions import ROSConfigError

    client = _FakeClient([{"twist": [0.1, 0.0], "stop": False}])
    adapter = _make_adapter(client)
    obs = _obs()
    del obs["images"]["camera1"]  # no RGB for the resolved camera slot
    with pytest.raises(ROSConfigError, match="camera"):
        adapter.step(obs, "go")


def test_adapter_sends_unit_depth_placeholder() -> None:
    # depth_input: none (DualVLN's nextdit System-1 never reads depth): a
    # unit-metre placeholder is sent (nonzero, so the sidecar's broken-sensor
    # guard accepts it).
    client = _FakeClient([{"twist": [0.1, 0.0], "stop": False}])
    adapter = _make_adapter(client)
    adapter.step(_obs(), "go")
    step_data = next(d for ep, d in client.calls if ep == "step")
    assert step_data is not None
    depth = step_data["depth"]
    assert depth.shape == (224, 224)
    assert float(depth.min()) == 1.0 and float(depth.max()) == 1.0


_SKILL = _REPO_ROOT / "rskills" / "rskill-internvla_n1-mobile_base-vln"
_SHA = "0123456789abcdef0123456789abcdef01234567"


def test_launcher_threads_the_revision_into_the_server_argv(tmp_path: Path) -> None:
    """The ``@<sha>`` pin reaches the server, which hands it to both loaders."""
    import argparse

    spec = importlib.util.spec_from_file_location(
        "internvla_n1_sidecar", _REPO_ROOT / "tools" / "internvla_n1_sidecar.py"
    )
    assert spec is not None and spec.loader is not None
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    args = argparse.Namespace(
        model="InternRobotics/InternVLA-N1-DualVLN", port=5781, quantization="none", revision=_SHA
    )
    wrapper = launcher._make_wrapper(work=tmp_path, source=tmp_path, args=args)
    assert repr(["--revision", _SHA]) in wrapper.read_text()
    server = (_REPO_ROOT / "tools" / "_internvla_n1_server.py").read_text()
    assert server.count("revision=a.revision") == 2  # model and processor loaders


def test_adapter_passes_the_manifest_revision_to_the_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned manifest's revision lands in the sidecar argv (seen in the no-spawn error)."""
    pytest.importorskip("zmq", reason="sidecar-wire group (pyzmq) not installed")
    import shutil
    import socket

    from openral_core import VLASpec
    from openral_core.exceptions import ROSConfigError
    from openral_sim.policies.internvla_n1 import _build_internvla_n1

    skill = tmp_path / _SKILL.name
    shutil.copytree(_SKILL, skill)
    manifest = skill / "rskill.yaml"
    pinned, n = re.subn(r"(InternVLA-N1-DualVLN)@[0-9a-f]{40}", rf"\1@{_SHA}", manifest.read_text())
    assert n == 1, "shipped manifest lost its weights_uri pin"
    manifest.write_text(pinned)
    with socket.socket() as probe:  # a port nothing listens on
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("OPENRAL_INTERNVLA_N1_SIDECAR_PORT", str(port))
    monkeypatch.setenv("OPENRAL_INTERNVLA_N1_AUTO_SPAWN", "0")
    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", "bf16")  # open run, no Pro
    env = type("Env", (), {"vla": VLASpec(id="internvla_n1", weights_uri=str(skill))})()
    with pytest.raises(ROSConfigError, match=f"--revision {_SHA}"):
        _build_internvla_n1(env)  # only .vla is read before connect


def test_shipped_manifest_declares_no_depth_input() -> None:
    """The DualVLN rSkill states it reads no depth, so no robot depth is required."""
    from openral_core import RSkillManifest, SensorModality

    manifest = RSkillManifest.from_yaml(str(_SKILL / "rskill.yaml"))
    assert manifest.policy_extras["depth_input"] == "none"
    assert [r.modality for r in manifest.sensors_required] == [SensorModality.RGB]


def _skill_with_depth_input(tmp_path: Path, depth_input: str | None) -> Path:
    """A copy of the shipped rSkill whose ``policy_extras.depth_input`` is replaced."""
    import shutil

    skill = tmp_path / _SKILL.name
    shutil.copytree(_SKILL, skill)
    manifest = skill / "rskill.yaml"
    replacement = "" if depth_input is None else f'policy_extras:\n  depth_input: "{depth_input}"\n'
    text, n = re.subn(r'policy_extras:\n  depth_input: "none"\n', replacement, manifest.read_text())
    assert n == 1, "shipped manifest lost its depth_input declaration"
    manifest.write_text(text)
    return skill


def _build_env(skill: Path, robot: str | None, **extra: Any) -> Any:
    from openral_core import RobotDescription, VLASpec

    description = (
        None
        if robot is None
        else RobotDescription.from_yaml(str(_REPO_ROOT / "robots" / robot / "robot.yaml"))
    )
    extra = {"camera_keys": ["head"], **extra}
    vla = VLASpec(id="internvla_n1", weights_uri=str(skill), extra=extra)
    return type("Env", (), {"vla": vla, "robot_description": description})()


@pytest.mark.parametrize(
    ("depth_input", "robot", "extra", "match"),
    [
        # No declaration at all: the manifest must say what depth it reads.
        (None, "panda_mobile", {}, "must declare policy_extras.depth_input"),
        # Reads depth, but panda_mobile's `head` is RGB only (front_depth is another
        # camera) and no estimator is configured: refused naming both fixes.
        ("metric", "panda_mobile", {}, "Set runtime.estimated_depth_camera: head"),
        # The estimator covers `head`: the robot check passes, the missing
        # observation transport is what refuses.
        ("metric", "panda_mobile", {"estimated_depth_camera": "head"}, "carries RGB only"),
        ("metric", None, {}, "none was given"),
    ],
)
def test_build_checks_depth_input_before_any_sidecar_boots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    depth_input: str | None,
    robot: str | None,
    extra: dict[str, Any],
    match: str,
) -> None:
    from openral_core.exceptions import ROSConfigError
    from openral_sim.policies.internvla_n1 import _build_internvla_n1

    # No sidecar may be contacted: every refusal precedes SidecarClient.connect.
    monkeypatch.setenv("OPENRAL_INTERNVLA_N1_AUTO_SPAWN", "0")
    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", "bf16")
    env = _build_env(_skill_with_depth_input(tmp_path, depth_input), robot, **extra)
    with pytest.raises(ROSConfigError, match=match):
        _build_internvla_n1(env)
