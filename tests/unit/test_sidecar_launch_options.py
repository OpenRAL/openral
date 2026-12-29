"""A run adopts only a sidecar that was started with its own options.

The clients compared the task only: a simulator left by a killed run went on with its old
instruction, camera list, image size and episode length, and the results were wrong without a
word. Each case builds the client of a real scene, reads its command line with the sidecar's own
parser, and compares what the sidecar would say it was started with to what the client asks for.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
from openral_core import BenchmarkScene, SimEnvironment, VLASpec
from openral_core.exceptions import ROSConfigError
from openral_core.sidecar_identity import require_sidecar_identity
from openral_sim.registry import POLICIES, SCENES
from openral_sim.sidecar import SidecarClient

pytest.importorskip("zmq", reason="sidecar tests require the `sidecar-wire` group")
pytest.importorskip("msgpack", reason="sidecar tests require the `sidecar-wire` group")

_ROOT = Path(__file__).resolve().parents[2]


class _Built(Exception):  # noqa: N818  reason: ends the build, no error
    pass


@pytest.fixture
def client_of(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., SidecarClient]:
    """The client that a scene (or its policy) builds, just before it starts the sidecar."""
    from openral_sim.backends import rlbench, robotwin

    # Installed by hand or over the network; nothing of it runs here.
    monkeypatch.setattr("openral_sim._deps.ensure_backend_deps", lambda _group: None)
    monkeypatch.setattr(robotwin, "_robotwin_root", lambda: tmp_path)
    monkeypatch.setattr(rlbench, "_coppeliasim_root", lambda: tmp_path)
    for name in ("ROBOTWIN", "RLBENCH"):
        monkeypatch.setenv(f"OPENRAL_{name}_SIDECAR_PYTHON", sys.executable)
    for name in ("3DDA_REPO", "3DDA_CHECKPOINT", "3DDA_INSTRUCTIONS", "3DDA_BOUNDS"):
        (tmp_path / name).touch()
        monkeypatch.setenv(f"OPENRAL_{name}", str(tmp_path / name))
    for name in ("LINGBOT_VLA", "LINGBOT_VLA2"):
        monkeypatch.setenv(f"OPENRAL_{name}_CKPT", str(tmp_path))
    clients: list[SidecarClient] = []

    def _connect(client: SidecarClient) -> None:
        clients.append(client)
        raise _Built

    monkeypatch.setattr(SidecarClient, "connect", _connect)

    def _build(kind: str, scene: str, **task: object) -> SidecarClient:
        env = _scene(scene)
        for name, value in task.items():
            setattr(env.scene if hasattr(env.scene, name) else env.task, name, value)
        if kind == "scene":
            build: Callable[[SimEnvironment], object] = SCENES.get(env.scene.id)
        else:
            skill = {
                "lingbot_vla": "lingbot-vla-4b-robotwin",
                "lingbot_vla2": "lingbot-vla-4b-robotwin",
                "diffuser_actor": "3d-diffuser-actor-rlbench",
            }[kind]
            if kind.startswith("lingbot"):
                env.scene.cameras = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
            env.vla = VLASpec(id=kind, weights_uri=str(_ROOT / "rskills" / skill))
            build = POLICIES.get(kind)
        with pytest.raises(_Built):
            build(env)
        return clients[-1]

    return _build


def _scene(name: str) -> SimEnvironment:
    scene = BenchmarkScene.from_yaml(str(_ROOT / "scenes" / "benchmark" / f"{name}.yaml"))
    return SimEnvironment(
        robot_id=scene.robot_id,
        scene=scene.scene,
        task=scene.task,
        vla=VLASpec(id="zero", weights_uri="mock://noop"),
    )


def _tool(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _said_by(tool: str, client: SidecarClient) -> dict[str, object]:
    """What the sidecar started with the client's command line says about itself."""
    argv = [str(word) for word in client.launch_argv]
    script = next(at for at, word in enumerate(argv) if "sidecar" in word and word.endswith(".py"))
    module = _tool(tool)
    # LingBot's launcher hands these words to its server unchanged.
    args = module._parse_args(argv[script + 1 :])
    if tool == "_lingbot_vla2_server":
        name = "LINGBOT_VLA" if args.variant == "v1" else "LINGBOT_VLA2"
        opened = module._opened_checkpoint(args.model, f"OPENRAL_{name}_CKPT")
        said = module._identity(args, opened)
    else:
        said = module._identity(args)
    return {**said, "instance": "5f0c"}


def _require(reply: object, client: SidecarClient) -> str:
    assert client.expected_identity is not None
    return require_sidecar_identity(
        reply,
        client.expected_identity,
        what=client.name,
        endpoint="tcp://127.0.0.1",
        hint=client.hint,
    )


_CASES = [
    ("robotwin_sidecar", "scene", "robotwin_lift_pot"),
    ("rlbench_sidecar", "scene", "rlbench_open_drawer"),
    ("rlbench_3dda_sidecar", "diffuser_actor", "rlbench_open_drawer"),
    ("_lingbot_vla2_server", "lingbot_vla", "robotwin_lift_pot"),
]


@pytest.mark.parametrize(("tool", "kind", "scene"), _CASES)
def test_a_run_accepts_the_sidecar_that_it_starts(
    tool: str, kind: str, scene: str, client_of: Callable[..., SidecarClient]
) -> None:
    client = client_of(kind, scene)
    assert client.expected_identity
    launched = _said_by(tool, client)
    reply = {"identity": launched}
    assert _require(reply, client) == "5f0c"


@pytest.mark.parametrize(
    ("tool", "scene", "change"),
    [
        (tool, scene, change)
        for tool, scene in (
            ("robotwin_sidecar", "robotwin_lift_pot"),
            ("rlbench_sidecar", "rlbench_open_drawer"),
        )
        for change in (
            {"instruction": "do something else"},
            {"max_steps": 7},
            {"success_key": "another"},
            {"observation_height": 128},
            {"observation_width": 128},
            {"cameras": ["wrist_right", "top"]},
        )
        if tool == "robotwin_sidecar" or "cameras" not in change  # RLBench's are fixed
    ],
)
def test_a_run_refuses_a_scene_sidecar_started_with_other_options(
    tool: str, scene: str, change: dict[str, object], client_of: Callable[..., SidecarClient]
) -> None:
    left_over = client_of("scene", scene)
    wanted = client_of("scene", scene, **change)
    assert wanted.port != left_over.port  # by default they do not even meet
    said = _said_by(tool, left_over)
    with pytest.raises(ROSConfigError, match=r"Another run, .* pick another port\. Set .*port"):
        _require({"identity": said}, wanted)


@pytest.mark.parametrize(
    ("tool", "kind", "scene", "setting", "value"),
    [
        ("_lingbot_vla2_server", "lingbot_vla", "robotwin_lift_pot", "LINGBOT_VLA_DEVICE", "cpu"),
        ("_lingbot_vla2_server", "lingbot_vla2", "robotwin_lift_pot", "LINGBOT_VLA2_ATTN", "eager"),
        *(
            ("rlbench_3dda_sidecar", "diffuser_actor", "rlbench_open_drawer", name, None)
            for name in ("3DDA_INSTRUCTIONS", "3DDA_BOUNDS")
        ),
    ],
)
def test_a_run_refuses_a_policy_sidecar_started_with_other_options(
    tool: str,
    kind: str,
    scene: str,
    setting: str,
    value: str | None,
    client_of: Callable[..., SidecarClient],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    left_over = client_of(kind, scene)
    (tmp_path / "another").touch()
    monkeypatch.setenv(f"OPENRAL_{setting}", value or str(tmp_path / "another"))
    wanted = client_of(kind, scene)
    said = _said_by(tool, left_over)
    with pytest.raises(ROSConfigError, match=r"Another run, .* pick another port\. Set .*port"):
        _require({"identity": said}, wanted)


def test_a_run_refuses_a_robotwin_sidecar_with_another_clock(
    client_of: Callable[..., SidecarClient],
) -> None:
    """One started by hand with ``--fallback-dt-s 0.1``: the simulated time ran 2.5x as fast."""
    client = client_of("scene", "robotwin_lift_pot")
    client.launch_argv[client.launch_argv.index("--fallback-dt-s") + 1] = "0.1"
    said = _said_by("robotwin_sidecar", client)
    with pytest.raises(ROSConfigError, match=r"serves \{'fallback_dt_s': 0\.1\}, not .*0\.04"):
        _require({"identity": said}, client)
