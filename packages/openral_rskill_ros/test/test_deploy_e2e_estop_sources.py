"""The deploy graph must spawn the three independent E-stop sources.

The defect this pins: ``packages/openral_safety_watchdog`` (deadman +
hardware pendant) and ``packages/openral_human_estop`` (the human forwarder)
shipped as complete, tested, "green" lifecycle nodes — and **no launch file
anywhere in the repo ever started them**. Both READMEs claimed they were
"brought up automatically by the ``openral deploy sim`` / ``deploy run``
graph"; ``deploy_e2e.launch.py``, the single launch behind both commands,
mentioned none of them. So the entire defense-in-depth E-stop layer — the one
CLAUDE.md §3 requires so a Python crash cannot leave motors energised — was
documentation, and nothing in the test suite noticed.

A unit-level assertion on the composed graph is the right shape for that:
the failure was structural (a node absent from the launch), not behavioural,
and it has to hold for **both** ``hal_mode`` values.

Real ``LaunchContext`` + real ``compose_runtime_graph`` per CLAUDE.md §1.11 —
same harness as ``test_deploy_e2e_prompt_router_autostart.py``.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("launch")
pytest.importorskip("launch_ros")
pytest.importorskip("openral_core")
pytest.importorskip("openral_safety")
pytest.importorskip("mujoco")

pytestmark = [
    pytest.mark.skipif(
        not os.environ.get("ROS_DISTRO"),
        reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
    ),
    # They compose hal_mode:=real, which the launch refuses on a networked graph.
    pytest.mark.usefixtures("host_confined_ros_graph"),
]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LAUNCH_FILE = _REPO_ROOT / "packages" / "openral_rskill_ros" / "launch" / "deploy_e2e.launch.py"
_AUTOSTART_SCRIPT = str(_REPO_ROOT / "tools" / "lifecycle_autostart.py")

_ESTOP_NODES = {
    "openral_deadman_watchdog": ("openral_safety_watchdog", "deadman_watchdog_node.py"),
    "openral_hardware_estop": ("openral_safety_watchdog", "hardware_estop_node.py"),
    "openral_human_estop_forwarder": ("openral_human_estop", "forwarder_node.py"),
}


def _import_launch_module() -> Any:
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_estop_sources", _LAUNCH_FILE)
    assert spec is not None and spec.loader is not None, f"failed to spec {_LAUNCH_FILE}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compose(
    hal_mode: str,
    hal_params_file: str = "/tmp/openral-test-hal-params.yaml",
    hardware_estop_device: str = "",
    robot: str = "ur5e",
) -> list[Any]:
    """Run the real launch composition for a plain deploy of ``robot``."""
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument

    module = _import_launch_module()
    ctx = LaunchContext()
    cfg = ctx.launch_configurations
    cfg["robot_yaml"] = str(_REPO_ROOT / "robots" / robot / "robot.yaml")
    cfg["hal_package"] = "openral_hal_node"
    cfg["hal_executable"] = "lifecycle_node.py"
    cfg["hal_node_name"] = "openral_hal_test"
    cfg["hal_params_file"] = hal_params_file
    for entity in module.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(ctx)
    cfg["hal_mode"] = hal_mode
    cfg["hardware_estop_device"] = hardware_estop_device
    cfg["enable_slam"] = "false"
    cfg["enable_nav2"] = "false"
    cfg["enable_octomap"] = "false"
    cfg["enable_object_detector"] = "false"
    cfg["enable_dashboard"] = "false"
    cfg["enable_reasoner"] = "true"
    return list(module.compose_runtime_graph(ctx))


def _text(value: Any) -> str:
    """Resolve a launch substitution (or an already-plain value) to text."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    return "".join(part.text for part in value if hasattr(part, "text"))


def _lifecycle_nodes(entities: list[Any]) -> dict[str, Any]:
    """``{node name: LifecycleNode}`` for every lifecycle node in the graph.

    ``LifecycleNode.node_name`` raises before ``execute()``, so read the
    name-mangled constructor field — the same accessor
    ``test_deploy_e2e_detector_available.py`` uses on the composed graph.
    """
    from launch_ros.actions import LifecycleNode

    found: dict[str, Any] = {}
    for entity in entities:
        if isinstance(entity, LifecycleNode):
            found[str(getattr(entity, "_Node__node_name", ""))] = entity
    return found


def _node_field(node: Any, attr: str) -> str:
    """Resolve a mangled ``Node`` constructor field back to plain text."""
    return _text(getattr(node, f"_Node__{attr}"))


def _params(node: Any) -> dict[str, Any]:
    """The literal parameter dict the launch passes to ``node``.

    launch_ros normalises every parameter value into a YAML text
    substitution before ``execute()`` (an empty string arrives as ``"\'\'\\n"``),
    so the text is round-tripped back through ``yaml.safe_load``.
    """
    import yaml

    resolved: dict[str, Any] = {}
    for block in node._Node__parameters:  # reason: no public accessor pre-execute
        if not hasattr(block, "items"):
            continue
        for key, value in block.items():
            resolved[_text(key).strip()] = yaml.safe_load(_text(value))
    return resolved


def _autostart_invocations(entities: list[Any]) -> dict[str, list[str]]:
    """``{--node target: full argv}`` for every ``lifecycle_autostart.py`` call."""
    from launch.actions import ExecuteProcess

    found: dict[str, list[str]] = {}
    for entity in entities:
        if not isinstance(entity, ExecuteProcess):
            continue
        parts = [sub.text for group in entity.cmd for sub in group if hasattr(sub, "text")]
        if not parts or _AUTOSTART_SCRIPT not in parts:
            continue
        found[parts[parts.index("--node") + 1]] = parts
    return found


def _autostart_script_targets(entities: list[Any]) -> list[str]:
    """The ``--node`` argument of every ``lifecycle_autostart.py`` invocation."""
    return list(_autostart_invocations(entities))


@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_all_three_estop_sources_are_in_the_graph(hal_mode: str) -> None:
    """Deadman + hardware pendant + human forwarder, on both deploy paths."""
    nodes = _lifecycle_nodes(_compose(hal_mode))
    for node_name, (package, executable) in _ESTOP_NODES.items():
        assert node_name in nodes, (
            f"{node_name} is not in the hal_mode={hal_mode} deploy graph — the "
            f"defense-in-depth E-stop source from {package} is not launched, so a crash in "
            "the in-band safety layer has nothing independent behind it (CLAUDE.md §3)."
        )
        node = nodes[node_name]
        assert _node_field(node, "package") == package
        assert _node_field(node, "node_executable") == executable


@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_estop_sources_autostart_via_the_poll_based_script(hal_mode: str) -> None:
    """A dropped ACTIVATE would leave an E-stop source silently in INACTIVE.

    Same Jazzy ``lifecycle_event_manager`` race the safety kernel, reasoner,
    prompt_router and HAL are already routed around: for these nodes it would
    mean an E-stop source that exists on the graph and can never fire.

    The pendant is the deliberate exception — it is only driven when a device
    is actually declared (see
    ``test_the_pendant_is_not_autostarted_when_no_device_is_declared``).
    """
    targets = _autostart_script_targets(_compose(hal_mode))
    for node_name in ("openral_deadman_watchdog", "openral_human_estop_forwarder"):
        assert f"/{node_name}" in targets, (
            f"/{node_name} is not driven by tools/lifecycle_autostart.py on hal_mode="
            f"{hal_mode}; a dropped ACTIVATE would leave it inert with no diagnostic."
        )


def _exited(action: Any, returncode: int) -> Any:
    from launch.events.process import ProcessExited

    return ProcessExited(
        action=action, name="p", cmd=["p"], cwd=None, env=None, pid=4242, returncode=returncode
    )


def _handle(entities: list[Any], event: Any, context: Any = None) -> list[Any]:
    """What the composed graph does on ``event`` (through launch's own matches/handle)."""
    from launch import LaunchContext
    from launch.actions import RegisterEventHandler

    done: list[Any] = []
    for entity in entities:
        if isinstance(entity, RegisterEventHandler) and entity.event_handler.matches(event):
            result = entity.event_handler.handle(event, context or LaunchContext())
            done += result if isinstance(result, list) else [result] if result else []
    return done


def _autostart(entities: list[Any], node: str) -> Any:
    from launch.actions import ExecuteProcess

    return next(
        e
        for e in entities
        if isinstance(e, ExecuteProcess)
        and node in [sub.text for group in e.cmd for sub in group if hasattr(sub, "text")]
    )


def _kernel_is_free(entities: list[Any], started: list[Any], returncode: int = 0) -> list[Any]:
    """What starts once the wait for a kernel that is not stopped, all of ``started``, ends."""
    (wait,) = started
    argv = [part.text for group in wait.cmd for part in group]
    assert argv[1] == str(_REPO_ROOT / "tools" / "wait_for_free_kernel.py")
    return _handle(entities, _exited(wait, returncode))


_MUST_BE_ACTIVE = ["/openral_safety_kernel", "/openral_deadman_watchdog", "/openral_hardware_estop"]


def _gate_of(hal_mode: str) -> tuple[list[Any], list[str]]:
    """A deploy with a declared pendant, and the nodes that hold the HAL back."""
    names = list(_MUST_BE_ACTIVE)
    if hal_mode == "real":
        names.append("/openral_human_estop_forwarder")
    return _compose(hal_mode, hardware_estop_device="/dev/openral-test-pendant"), names


def _open_the_gate(entities: list[Any], names: list[str]) -> None:
    started: list[Any] = []
    for name in names:
        started = _handle(entities, _exited(_autostart(entities, name), 0))
    assert _kernel_is_free(entities, started)


@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_the_driver_starts_only_after_everything_that_can_stop_it(hal_mode: str) -> None:
    entities, names = _gate_of(hal_mode)
    assert "/openral_hal_test" not in _autostart_script_targets(entities)
    for name in names:
        assert "--required" in _autostart_invocations(entities)[name]
    started: list[Any] = []
    for name in names:
        assert not started, f"the driver did not wait for {name}"
        started = _handle(entities, _exited(_autostart(entities, name), 0))
    assert _autostart_script_targets(started) == []
    assert _autostart_script_targets(_kernel_is_free(entities, started)) == ["/openral_hal_test"]


@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_while_the_driver_waits_for_a_reset_the_deploy_is_guarded_as_before(hal_mode: str) -> None:
    """No driver after a wait that ended otherwise; a dead stop source still ends the deploy."""
    from launch import LaunchContext

    entities, names = _gate_of(hal_mode)
    started: list[Any] = []
    for name in names:
        started = _handle(entities, _exited(_autostart(entities, name), 0))
    with pytest.raises(RuntimeError, match=r"^FATAL: .*whether the safety kernel is stopped"):
        _kernel_is_free(entities, started, returncode=1)
    for name in names:
        with pytest.raises(RuntimeError, match=rf"^FATAL: .*{name}"):
            _handle(entities, _exited(_lifecycle_nodes(entities)[name.lstrip("/")], -9))
    stopping = LaunchContext()
    stopping._set_is_shutdown(True)
    for returncode in (0, 1):  # Ctrl+C reaches the wait too
        assert _handle(entities, _exited(started[0], returncode), stopping) == []


def test_a_real_hal_that_dies_before_the_driver_starts_ends_the_deploy() -> None:
    """The reset that the deploy waits for refuses without the HAL. Later the arm may be held."""
    entities, names = _gate_of("real")
    hal = _exited(_lifecycle_nodes(entities)["openral_hal_test"], 1)
    with pytest.raises(RuntimeError, match=r"^FATAL: the HAL node \(/openral_hal_test\) exited 1"):
        _handle(entities, hal)
    _open_the_gate(entities, names)
    assert _handle(entities, hal) == []


@pytest.mark.parametrize(("hal_mode", "named"), [("sim", []), ("real", ["--robot", "test"])])
def test_the_wait_names_the_robot_of_a_real_deploy(hal_mode: str, named: list[str]) -> None:
    """Without it the printed reset command would not find a real robot's ROS domain."""
    entities, names = _gate_of(hal_mode)
    for name in names:
        started = _handle(entities, _exited(_autostart(entities, name), 0))
    assert [part.text for group in started[0].cmd for part in group][2:] == named


@pytest.mark.parametrize("secured", [False, True])
def test_a_vendors_driver_waits_for_the_gate_too(
    secured: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The vendor's ``ros2_control_node`` powers the arms, not the HAL of these robots."""
    from launch.actions import GroupAction, IncludeLaunchDescription
    from openral_core.ros_security import ENCLAVE_OVERRIDE_ENV, HAL_ENCLAVE

    # The repo's own bringup package, as an install would show it.
    share = tmp_path / "share"
    index = share / "ament_index" / "resource_index" / "packages"
    index.mkdir(parents=True)
    (index / "openral_hal_openarm").touch()
    (share / "openral_hal_openarm").symlink_to(_REPO_ROOT / "packages" / "openral_hal_openarm")
    monkeypatch.setenv("AMENT_PREFIX_PATH", f"{tmp_path}:{os.environ['AMENT_PREFIX_PATH']}")

    def includes(entities: list[Any]) -> list[str]:
        parts = [
            part
            for entity in entities
            for part in (entity.get_sub_entities() if isinstance(entity, GroupAction) else [entity])
        ]
        return [
            _text(part.launch_description_source._LaunchDescriptionSource__location)
            for part in parts
            if isinstance(part, IncludeLaunchDescription)
        ]

    module = _import_launch_module()
    if secured:
        env = {ENCLAVE_OVERRIDE_ENV: HAL_ENCLAVE}
        monkeypatch.setattr(module, "_hand_off_enclaves", lambda _context: lambda _enclave: env)
    monkeypatch.setitem(globals(), "_import_launch_module", lambda: module)
    entities = _compose("real", robot="openarm")
    assert not any("openral_hal_openarm" in path for path in includes(entities))
    started: list[Any] = []
    for name in (
        "/openral_safety_kernel",
        "/openral_deadman_watchdog",
        "/openral_human_estop_forwarder",
    ):
        assert not started, f"the driver did not wait for {name}"
        started = _handle(entities, _exited(_autostart(entities, name), 0))
    started = _kernel_is_free(entities, started)
    assert isinstance(started[0], GroupAction) is secured
    assert [Path(path).name for path in includes(started)] == ["real_bringup.launch.py"]
    assert _autostart_script_targets(started) == ["/openral_hal_test"]


@pytest.mark.parametrize(
    ("command", "left"),
    [
        ("ros2_control_node", "exited -11"),
        ("ur_ros2_control_node", "exited -11"),
        ("spawner", "was killed"),
    ],
)
def test_the_end_of_a_vendors_driver_is_remembered_past_a_ctrl_c(
    command: str, left: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The graph stays up without it, and a later Ctrl+C must not free the next start."""
    from launch import LaunchContext
    from launch.actions import ExecuteProcess, OpaqueFunction
    from launch.events.process import ProcessExited

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    entities = _compose("real")
    begin = next(e for e in entities if isinstance(e, OpaqueFunction))
    begin.execute(LaunchContext())
    path = f"/opt/ros/jazzy/lib/controller_manager/{command}"
    vendor = ExecuteProcess(cmd=[path])
    event = ProcessExited(
        action=vendor, name="p", cmd=["nice", path], cwd=None, env=None, pid=4242, returncode=-11
    )
    assert _handle(entities, event) == []
    (note,) = (tmp_path / "openral" / "safety").glob("*.unplanned")
    assert left in note.read_text()


@pytest.mark.parametrize("what", ["its autostart fails", "it dies while it starts"])
@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_a_deploy_ends_when_something_that_can_stop_the_robot_does_not_start(
    hal_mode: str, what: str
) -> None:
    """The line names the node and repeats its own error; launch then exits 1."""
    from launch.events.process import ProcessStderr

    entities, names = _gate_of(hal_mode)
    for name in names:
        node = _lifecycle_nodes(entities)[name.lstrip("/")]
        said = ProcessStderr(
            text=b"[ERROR] [1.2] [n]: envelope refused: no limits\n[INFO] shutting down\n",
            action=node, name="p", cmd=["p"], cwd=None, env=None, pid=4242,
        )  # fmt: skip
        _handle(entities, said)
        ended = node if what == "it dies while it starts" else _autostart(entities, name)
        with pytest.raises(RuntimeError, match=rf"^FATAL: .*{name}.*envelope refused: no limits"):
            _handle(entities, _exited(ended, 1))


@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_a_deploy_ends_when_one_that_was_up_dies_before_the_driver_starts(hal_mode: str) -> None:
    entities, names = _gate_of(hal_mode)
    _handle(entities, _exited(_autostart(entities, names[0]), 0))
    with pytest.raises(RuntimeError, match=rf"^FATAL: .*{names[0]}"):
        _handle(entities, _exited(_lifecycle_nodes(entities)[names[0].lstrip("/")], -9))


def test_a_simulated_deploy_says_once_that_its_forwarder_is_missing() -> None:
    """Its autostart fails, or it was up and died before the gate opened, or both."""
    import structlog
    from launch import LaunchContext

    def said(*exits: tuple[str, int], context: Any = None) -> list[Any]:
        entities, names = _gate_of("sim")
        with structlog.testing.capture_logs() as logs:
            for who, returncode in exits:
                if who == "gate":
                    _open_the_gate(entities, names)
                    continue
                node = _lifecycle_nodes(entities)["openral_human_estop_forwarder"]
                autostart = _autostart(entities, "/openral_human_estop_forwarder")
                _handle(
                    entities, _exited(node if who == "node" else autostart, returncode), context
                )
        return [entry["log_level"] for entry in logs if entry["event"].endswith("der_missing")]

    assert said(("autostart", 1)) == ["error"]
    assert said(("autostart", 0), ("node", -9)) == ["error"]
    assert said(("autostart", 0), ("node", 0)) == ["error"], "nobody asked it to end"
    assert said(("node", 1), ("autostart", 1)) == ["error"]
    assert said(("autostart", 0), ("gate", 0)) == []
    assert said(("autostart", 0), ("gate", 0), ("node", -9)) == [], "the deadman's stop says so"
    stopping = LaunchContext()
    stopping._set_is_shutdown(True)
    assert said(("node", -2), ("autostart", 1), context=stopping) == []


@pytest.mark.parametrize("returncode", [0, -9])
@pytest.mark.parametrize("name", ["openral_human_estop_forwarder", "openral_hardware_estop"])
@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_the_deadman_is_told_at_once_when_a_stop_source_exits(
    hal_mode: str, name: str, returncode: int
) -> None:
    """DDS would show it the dead process only 10 to 20 s later."""
    import signal

    from launch import LaunchContext
    from launch.actions import EmitEvent
    from launch.events.process import SignalProcess

    entities, names = _gate_of(hal_mode)
    _open_the_gate(entities, names)
    nodes = _lifecycle_nodes(entities)
    event = _exited(nodes[name], returncode)
    (told,) = [a.event for a in _handle(entities, event) if isinstance(a, EmitEvent)]
    assert isinstance(told, SignalProcess)
    assert told.signal == signal.SIGUSR1
    assert [n for n, node in nodes.items() if told.process_matcher(node)] == [
        "openral_deadman_watchdog"
    ]

    stopping = LaunchContext()
    stopping._set_is_shutdown(True)
    assert _handle(entities, event, stopping) == []


@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_a_deploy_does_not_end_when_the_kernel_or_a_stop_source_dies_later(
    hal_mode: str,
) -> None:
    """Ending it could drop an arm. The deadman stops the robot when a stop source dies."""
    from launch.actions import Shutdown

    entities, names = _gate_of(hal_mode)
    _open_the_gate(entities, names)
    for name in names:
        if name != "/openral_deadman_watchdog":  # its own rule, below
            node = _lifecycle_nodes(entities)[name.lstrip("/")]
            assert not any(isinstance(a, Shutdown) for a in _handle(entities, _exited(node, -9)))
    deadman = _params(_lifecycle_nodes(entities)["openral_deadman_watchdog"])
    assert deadman["stop_sources"] == "openral_human_estop_forwarder,openral_hardware_estop"


@pytest.mark.parametrize("returncode", [0, 1, -2, -9])
@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_the_graph_does_not_outlive_its_deadman(hal_mode: str, returncode: int) -> None:
    """Any exit of the watchdog node ends the graph, a clean one included.

    ``deadman_watchdog_node`` returns 0 when it alone is SIGINT'd, and the graph then ran
    on with no independent E-stop source. While the graph is already going down, its exit
    is expected and adds nothing.
    """
    from launch import LaunchContext
    from launch.actions import Shutdown

    entities, names = _gate_of(hal_mode)
    event = _exited(_lifecycle_nodes(entities)["openral_deadman_watchdog"], returncode)
    _open_the_gate(entities, names)
    assert any(isinstance(a, Shutdown) for a in _handle(entities, event)), (
        f"the deadman exited {returncode} and the graph kept running"
    )

    stopping = LaunchContext()
    stopping._set_is_shutdown(True)
    assert _handle(entities, event, stopping) == []


def test_the_pendant_is_not_autostarted_when_no_device_is_declared() -> None:
    """Its expected refusal must not become the noise a real failure hides in.

    With no pendant on the host the node is *supposed* to fail configure.
    Driving it anyway emits that failure on every single deploy, and an
    operator who learns to ignore it also ignores a deadman that failed to
    activate — the two look identical in the log.
    """
    targets = _autostart_script_targets(_compose("sim"))
    assert "/openral_hardware_estop" not in targets, (
        "the pendant is autostarted with no device declared; its routine, expected "
        "configure failure then masks a genuine E-stop source failure"
    )


def test_deadman_is_gated_on_the_runners_own_action_status() -> None:
    """Free-running, the deadman would E-stop every boot within its deadline.

    ``/openral/safe_action`` only carries chunks while an ``ExecuteRskill``
    goal runs, so the gate is what makes launching the watchdog possible at
    all. Losing it does not merely weaken the watchdog — it bricks every
    deploy, and the estop latches.

    It must be the **action status** topic specifically. The advisory
    ``/openral/reward/active_task`` has two publishers, and the reasoner's
    dispatch watchdog clears it precisely when the runner dies after accepting
    a goal — which is the deadman's headline scenario. Gating on that topic
    lets one node silence the watchdog for the case it exists to catch.
    """
    params = _params(_lifecycle_nodes(_compose("sim"))["openral_deadman_watchdog"])
    assert params.get("arm_status_topic") == "/openral/execute_rskill/_action/status", (
        f"deadman arm_status_topic is {params.get('arm_status_topic')!r}, not the runner's "
        "ExecuteRskill action-status topic — an idle deploy publishes no /openral/safe_action, "
        "so an ungated watchdog E-stops the robot seconds after boot, and an advisory gate can "
        "be closed by a second publisher exactly when the runner dies."
    )
    # Not the node's 0.2 s standalone default: one VLA inference separates two
    # consecutive chunks in a real rollout.
    assert float(params["safe_action_deadline_s"]) >= 1.0
    # And the arm -> first-chunk wait must be bounded, or a runner that dies
    # before its first chunk holds the window open forever.
    assert float(params["first_chunk_deadline_s"]) > 0.0


def test_hardware_estop_declares_no_device_by_default() -> None:
    """No pendant driver ships here; the default must not imply one exists."""
    params = _params(_lifecycle_nodes(_compose("sim"))["openral_hardware_estop"])
    assert params["device"] == "", (
        "the deploy graph declares a hardware E-stop device by default — with no vendor "
        "driver in this repo the node would poll a stub that answers 'not pressed' forever, "
        "which is indistinguishable from an armed pendant."
    )


@pytest.mark.parametrize(("hal_mode", "armed"), [("real", True), ("sim", False)])
def test_a_real_hal_arms_the_tracking_watch(hal_mode: str, armed: bool) -> None:
    """A real HAL raises /openral/estop when a joint does not follow its command.

    ``openral_hal._tracking_watch``: on the Orin cell the drives went limp while the
    stack kept commanding and nothing noticed. The launch arms the watch (1.0 s) for a
    real HAL only; a sim twin tracks by construction, and a params-file value still wins.
    """
    params = _params(_lifecycle_nodes(_compose(hal_mode))["openral_hal_test"])
    assert (params.get("tracking_fault_window_s") == 1.0) is armed


@pytest.mark.parametrize("window", [0.0, -1.0, ".inf", "true"])
def test_a_params_file_cannot_turn_the_tracking_watch_off_on_a_real_hal(
    tmp_path: Path, window: object
) -> None:
    """A real arm always runs the tracking watch: a params file may retune it, never disable it."""
    from openral_core.exceptions import ROSConfigError

    params_file = tmp_path / "hal.yaml"
    params_file.write_text(
        f"/**:\n  ros__parameters:\n    tracking_fault_window_s: {window}\n", encoding="utf-8"
    )
    with pytest.raises(ROSConfigError, match="tracking_fault_window_s"):
        _compose("real", str(params_file))
    # The same file is fine on a sim twin, where the watch is not armed.
    _compose("sim", str(params_file))


def test_only_a_real_deploy_remembers_a_stop_across_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernel of a real robot gets a stop record of its own unit; a sim world gets none."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("OPENRAL_UNIT_SERIAL", "cell-7")
    kernel = _params(_lifecycle_nodes(_compose("real"))["openral_safety_kernel"])
    assert kernel["stop_record_file"] == str(tmp_path / "openral" / "safety" / "ur5e@cell-7.stop")
    # The same arm, stopped when it ran without its serial, is not free under its serial.
    assert kernel["other_stop_records"] == str(tmp_path / "openral" / "safety" / "ur5e.stop")
    sim = _params(_lifecycle_nodes(_compose("sim"))["openral_safety_kernel"])
    assert not sim["stop_record_file"]
    assert not sim["other_stop_records"], "each sim is a new world"
