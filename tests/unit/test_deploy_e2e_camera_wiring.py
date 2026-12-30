"""The deploy launch derives its camera topics from the robot manifest, not from a guess.

Three consumers used to keep a node-default camera name that most robots do not
declare — the reasoner's completion camera (``top``) and the world-state
object-lift depth fallback and octomap's ``cloud_in`` (``front_depth``) — so
on every other robot they subscribed to a topic nothing publishes and silently
did nothing. The launch now resolves them from the manifest; these tests pin that resolution on real
manifests.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
from openral_core import RobotDescription

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCH = REPO_ROOT / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"


@pytest.fixture(scope="module")
def launch_module() -> object:
    """The real launch file, loaded by path — it is not an importable package."""
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_cameras", LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_cameras"] = module
    spec.loader.exec_module(module)
    return module


def _robot(name: str) -> RobotDescription:
    return RobotDescription.from_yaml(str(REPO_ROOT / "robots" / name / "robot.yaml"))


@pytest.mark.parametrize(
    ("robot", "camera"),
    [
        ("panda_mobile", "shoulder_left"),  # optical-framed RGB wins over the first (head)
        ("so101_follower", "top"),  # no optical frame: the manifest's first RGB sensor
        ("ur5e", ""),  # no RGB sensor at all: empty disables the subscription
    ],
)
def test_primary_rgb_camera_follows_the_manifest(
    launch_module: object, robot: str, camera: str
) -> None:
    assert launch_module._primary_rgb_camera(_robot(robot).sensors) == camera  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("robot", "camera"),
    [("panda_mobile", "front_depth"), ("openarm", "head_zed"), ("so101_follower", "")],
)
def test_depth_camera_names_the_manifests_depth_sensor(
    launch_module: object, robot: str, camera: str
) -> None:
    assert launch_module._depth_camera(_robot(robot)) == camera  # type: ignore[attr-defined]


def test_the_launch_no_longer_hardcodes_either_camera() -> None:
    """The consumers' node defaults must not survive as literals in the launch."""
    source = LAUNCH.read_text(encoding="utf-8")
    assert "/openral/cameras/top/image" not in source
    assert 'reasoner_params["completion_camera_topic"]' in source
    # The lift fallback and octomap share one derivation (openral_core.deploy_cloud_topic).
    assert '"object_depth_points_topic": deploy_cloud_topic(' in source
    assert "octomap_cloud_topic = _octomap_cloud_topic(\n" in source
    assert "/openral/cameras/front_depth/points" not in source


@pytest.mark.parametrize(
    ("pinned", "robot", "hal_mode", "topic"),
    [
        ("", "openarm", "sim", "/openral/cameras/head_zed/points"),  # the sim bridge's cloud
        ("", "panda_mobile", "sim", "/openral/cameras/front_depth/points"),
        # A scene pin (a real depth driver) wins over the derivation.
        (
            "/zed/zed_node/point_cloud/cloud_registered",
            "openarm",
            "real",
            "/zed/zed_node/point_cloud/cloud_registered",
        ),
        ("/camera/depth/color/points", "so101_follower", "sim", "/camera/depth/color/points"),
    ],
)
def test_octomap_cloud_topic_prefers_the_pin_then_the_manifest(
    launch_module: object, pinned: str, robot: str, hal_mode: str, topic: str
) -> None:
    got = launch_module._octomap_cloud_topic(pinned, _robot(robot), hal_mode)  # type: ignore[attr-defined]
    assert got == topic


@pytest.mark.parametrize(
    ("robot", "hal_mode"),
    [
        ("so101_follower", "sim"),  # no depth sensor at all
        # A depth camera, but on real hardware only the sim bridge's name would be derived.
        ("panda_mobile", "real"),
        ("openarm", "real"),
    ],
)
def test_octomap_without_a_published_cloud_fails_loud(
    launch_module: object, robot: str, hal_mode: str
) -> None:
    """Octomap must never map silence behind healthy nodes, even from a direct ros2 launch."""
    from openral_core.exceptions import ROSConfigError

    with pytest.raises(ROSConfigError, match=robot):
        launch_module._octomap_cloud_topic("", _robot(robot), hal_mode)  # type: ignore[attr-defined]


def test_real_deploy_picks_a_bound_camera(launch_module: object) -> None:
    """On a real deploy only a camera with a ``deploy_binding`` has a topic.

    The OpenArm manifest binds all its cameras (a deploy scene never touches a robot
    camera), so the real pick equals the sim pick, ``top``. Strip the bindings
    and a camera the manifest leaves unbound is a dead topic on the real cell: with only
    ``wrist_left`` bound the completion/detector camera must be ``wrist_left``; with no
    binding at all it is empty, which disables the subscription instead of subscribing
    to silence.
    """
    from openral_core import publishing_sensors

    arm = _robot("openarm")
    only_left = [
        s if s.name == "wrist_left" else s.model_copy(update={"deploy_binding": None})
        for s in arm.sensors
    ]
    unbound = [s.model_copy(update={"deploy_binding": None}) for s in arm.sensors]
    pick = launch_module._primary_rgb_camera  # type: ignore[attr-defined]
    assert pick(publishing_sensors(arm.sensors, [], "sim")) == "top"
    assert pick(publishing_sensors(arm.sensors, [], "real")) == "top"
    assert pick(publishing_sensors(only_left, [], "real")) == "wrist_left"
    assert pick(publishing_sensors(unbound, [], "real")) == ""


@pytest.mark.parametrize("robot", ["makermods_metal", "makermods_metal_station"])
def test_real_deploy_names_the_top_cameras_optical_child(launch_module: object, robot: str) -> None:
    """#627: the launch's optical child for ``top`` is exactly the lift's frame.

    The object lift looks the body-convention ``top`` camera up in its optical child
    (``image_frame_id``); on hardware only the launch publishes it. In sim the sensor
    bridge does, so the launch must not.
    """
    from openral_core.depth_extrinsic import image_frame_id

    sensors = _robot(robot).sensors
    top = next(s for s in sensors if s.name == "top")
    mounts = launch_module._optical_mounts  # type: ignore[attr-defined]
    assert mounts(sensors, "real") == {"top_camera": image_frame_id(top, sensors)}
    assert image_frame_id(top, sensors) == "top_camera_optical_frame"
    assert mounts(sensors, "sim") == {}


@pytest.mark.parametrize(
    "robot", sorted(p.parent.name for p in (REPO_ROOT / "robots").glob("*/robot.yaml"))
)
def test_real_launch_publishes_every_optical_child_a_consumer_names(
    launch_module: object, robot: str
) -> None:
    """#641: on every manifest the real launch hangs exactly the optical children of
    ``test_optical_mount.MOUNTS`` (written out by hand) under their mounts, and those
    are the frames the object lift (``image_frame_id``) and the DA3 resolver name."""
    from openral_core.depth_extrinsic import image_frame_id, resolve_estimated_depth_camera

    from tests.unit.test_optical_mount import MOUNTS, lift_sensors

    sensors = lift_sensors(robot)
    want = MOUNTS.get(robot, {})
    optical_mounts = launch_module._optical_mounts  # type: ignore[attr-defined]  # reason: module loaded by path
    mounts = optical_mounts(sensors, "real")
    # A mount frame that is already optical needs no child.
    assert mounts == {frame: opt for _, frame, opt in want.values() if opt != frame}
    assert optical_mounts(sensors, "sim") == {}
    for spec in sensors:
        if spec.modality != "rgb":
            continue
        frame = image_frame_id(spec, sensors)
        assert frame == spec.frame_id or frame in {opt for _, _, opt in want.values()}
        da3 = resolve_estimated_depth_camera(sensors, spec.name, hal_mode="real")
        if da3.optical_parent is not None:
            assert mounts[da3.optical_parent] == da3.cloud_frame == frame


def _compose(launch_module: object, monkeypatch: pytest.MonkeyPatch, **overrides: str) -> list[str]:
    """Node names of the real ``compose_runtime_graph``, every other arg at its default."""
    actions, _ = _compose_actions(launch_module, monkeypatch, **overrides)
    return [n for a in actions if (n := getattr(a, "_Node__node_name", None))]


def _compose_actions(
    launch_module: object, monkeypatch: pytest.MonkeyPatch, **overrides: str
) -> tuple[list[object], object]:
    """The real ``compose_runtime_graph``'s actions and the context it ran in."""
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument

    for dep in ("openral_safety",):
        pytest.importorskip(dep, reason=f"{dep} is imported by compose_runtime_graph")
    # A real deploy refuses a ROS graph that reaches other hosts.
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.delenv("ROS_STATIC_PEERS", raising=False)
    context = LaunchContext()
    for action in launch_module.generate_launch_description().entities:  # type: ignore[attr-defined]
        if isinstance(action, DeclareLaunchArgument):
            default = "".join(s.perform(context) for s in action.default_value or [])
            context.launch_configurations[action.name] = overrides.get(action.name, default)
    return launch_module.compose_runtime_graph(context), context  # type: ignore[attr-defined]


def test_real_launch_publishes_the_optical_child_once(
    launch_module: object, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#627: a real MakerMods launch publishes ``top_camera -> top_camera_optical_frame``.

    With DA3 estimated depth on ``top`` too, whose cloud frame is that same child, the
    estimated-depth leg reuses it instead of starting a second, same-named publisher.
    ``top`` is bound to a driver topic here: a real estimated-depth camera needs one.
    """
    import yaml

    manifest = yaml.safe_load((REPO_ROOT / "robots/makermods_metal/robot.yaml").read_text())
    top = next(s for s in manifest["sensors"] if s["name"] == "top")
    top["deploy_binding"] = {"backend": "ros2_image", "backend_params": {"topic": "/top/image"}}
    robot_yaml = tmp_path / "robot.yaml"
    robot_yaml.write_text(yaml.safe_dump(manifest))
    names = _compose(
        launch_module,
        monkeypatch,
        robot_yaml=str(robot_yaml),
        hal_mode="real",
        estimated_depth_camera="top",
    )
    optical = [n for n in names if n.endswith("_optical_frame")]
    assert optical == ["static_top_camera_to_top_camera_optical_frame"]


def test_sim_launch_leaves_the_optical_child_to_the_bridge(
    launch_module: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In sim the sensor bridge publishes the optical child; the launch adds none."""
    names = _compose(
        launch_module,
        monkeypatch,
        robot_yaml=str(REPO_ROOT / "robots/makermods_metal/robot.yaml"),
        hal_mode="sim",
    )
    assert not [n for n in names if n.endswith("_optical_frame")]


def test_octomap_without_a_cloud_runs_an_active_reasoner_peer_depth_provider(
    launch_module: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A direct ``ros2 launch`` of the WidowX twin with octomap on and no cloud.

    The launch picks ``top`` (``auto_estimated_depth_camera``), runs the provider as a
    lifecycle node autostarted ACTIVE, and lists it as a reasoner lifecycle peer but not as
    a VRAM peer (deactivating it frees no VRAM: the model lives in the sidecar).
    """
    from launch.actions import ExecuteProcess
    from launch_ros.actions import LifecycleNode
    from launch_ros.utilities import evaluate_parameters

    # The twin's coverage ball exceeds the voxel cap at the default 0.015 m.
    monkeypatch.setenv("OPENRAL_OCTOMAP_RESOLUTION_M", "0.03")
    actions, context = _compose_actions(
        launch_module,
        monkeypatch,
        robot_yaml=str(REPO_ROOT / "robots/widowx/robot.yaml"),
        hal_mode="sim",
        enable_octomap="true",
        enable_reasoner="true",
    )
    nodes = {n: a for a in actions if (n := getattr(a, "_Node__node_name", None))}
    assert isinstance(nodes["openral_estimated_depth_provider"], LifecycleNode)
    params: dict[str, object] = {}
    for p in evaluate_parameters(context, nodes["openral_reasoner"]._Node__parameters):  # type: ignore[attr-defined]
        if isinstance(p, dict):
            params.update(p)
    assert "openral_estimated_depth_provider" in params["lifecycle_peer_node_ids"]  # type: ignore[operator]
    assert "openral_estimated_depth_provider" not in params.get("vram_lifecycle_peers", ())  # type: ignore[operator]
    autostarts = [
        " ".join("".join(s.perform(context) for s in arg) for arg in a.cmd)  # type: ignore[attr-defined]
        for a in actions
        if type(a) is ExecuteProcess  # a Node is one too, with ROS-only substitutions
    ]
    assert any("/openral_estimated_depth_provider --target active" in c for c in autostarts)


@pytest.mark.parametrize("preload", ["", "OpenRAL/rskill-pi05-openarm-restock_subtasks-bf16"])
def test_the_reasoner_learns_the_runners_preload(
    launch_module: object, monkeypatch: pytest.MonkeyPatch, preload: str
) -> None:
    """The skill the runner preloads reaches the reasoner as ``preloaded_rskill_id``, so its
    first dispatch is not refused by a free-VRAM probe its own weights fail; no preload, no
    parameter."""
    from launch_ros.utilities import evaluate_parameters

    actions, context = _compose_actions(
        launch_module,
        monkeypatch,
        robot_yaml=str(REPO_ROOT / "robots/openarm/robot.yaml"),
        hal_mode="sim",
        enable_reasoner="true",
        preload_rskill_id=preload,
    )
    nodes = {n: a for a in actions if (n := getattr(a, "_Node__node_name", None))}
    params: dict[str, object] = {}
    for p in evaluate_parameters(context, nodes["openral_reasoner"]._Node__parameters):  # type: ignore[attr-defined]
        if isinstance(p, dict):
            params.update(p)
    assert params.get("preloaded_rskill_id") == (preload or None)


@pytest.mark.parametrize("hal_mode", ["real", "sim"])
def test_the_runner_is_told_of_the_deadman_that_every_deploy_has(
    launch_module: object, monkeypatch: pytest.MonkeyPatch, hal_mode: str
) -> None:
    """``needs_deadman``: no Nav2 goal before the deadman has heard of it."""
    from launch_ros.utilities import evaluate_parameters

    actions, context = _compose_actions(
        launch_module,
        monkeypatch,
        robot_yaml=str(REPO_ROOT / "robots/so100_follower/robot.yaml"),
        hal_mode=hal_mode,
    )
    nodes = {getattr(a, "node_executable", None): a for a in actions}
    assert "deadman_watchdog_node.py" in nodes
    # Without a node name in the launch, the values reach every node that runtime_node composes.
    params: dict[str, object] = {}
    for p in evaluate_parameters(context, nodes["runtime_node"]._Node__parameters):  # type: ignore[attr-defined]
        if isinstance(p, dict):
            params.update(p)
    assert (params["hal_mode"], params["needs_deadman"]) == (hal_mode, True)


def test_a_releasing_runner_gives_the_reasoner_no_residency(
    launch_module: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``release_rskill_after_goal``: the runner holds no policy between goals, so the
    reasoner is told that and not handed a preload to assume resident."""
    from launch_ros.utilities import evaluate_parameters

    actions, context = _compose_actions(
        launch_module,
        monkeypatch,
        robot_yaml=str(REPO_ROOT / "robots/openarm/robot.yaml"),
        hal_mode="sim",
        enable_reasoner="true",
        preload_rskill_id="OpenRAL/rskill-pi05-openarm-restock_subtasks-bf16",
        release_rskill_after_goal="true",
    )
    nodes = {n: a for a in actions if (n := getattr(a, "_Node__node_name", None))}
    params: dict[str, object] = {}
    for p in evaluate_parameters(context, nodes["openral_reasoner"]._Node__parameters):  # type: ignore[attr-defined]
        if isinstance(p, dict):
            params.update(p)
    assert params.get("preloaded_rskill_id") is None
    assert params.get("runner_releases_rskill") is True


def _fire_exit(actions: list[object], context: object, target: object, returncode: int) -> int:
    """Run every handler registered for ``target``'s exit; return how many matched."""
    from launch.actions import RegisterEventHandler
    from launch.events.process import ProcessExited

    event = ProcessExited(
        action=target, name="p", cmd=["p"], cwd=None, env=None, pid=1, returncode=returncode
    )
    ran = 0
    for h in (a.event_handler for a in actions if isinstance(a, RegisterEventHandler)):
        if h.matches(event):
            # launch keeps the callback private; handle() would also need launch_ros locals
            run = h._OnActionEventBase__on_event
            assert run is not None, "launch renamed OnProcessExit's callback"
            assert not run(event, context)  # a fatal exit raises, a clean one does nothing
            ran += 1
    return ran


def _started_by_the_gate(actions: list[object], context: object) -> list[object]:
    """What starts once the safety kernel is found free: the robot's driver, the HAL autostart."""
    from launch.actions import ExecuteProcess, RegisterEventHandler
    from launch.events.process import ProcessExited

    for h in (a.event_handler for a in actions if isinstance(a, RegisterEventHandler)):
        wait: Any = getattr(h, "_OnActionEventBase__action_matcher", None)
        if type(wait) is ExecuteProcess and "wait_for_free_kernel.py" in str(
            [s.perform(context) for part in wait.cmd for s in part]
        ):
            event = ProcessExited(
                action=wait, name="p", cmd=["p"], cwd=None, env=None, pid=1, returncode=0
            )
            return list(h._OnActionEventBase__on_event(event, context))
    raise AssertionError("nothing waits for a free safety kernel")


def test_a_sim_hal_that_never_activates_or_dies_ends_the_graph_non_zero(
    launch_module: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sim HAL whose configure was refused (the Isaac reset-hold guard, openral#840), or
    whose node dies, ends the graph by raising: launch logs the FATAL line at ERROR, shuts
    down and exits 1, so a fleet launcher or script reading the exit code sees a failure.
    Once the graph is already shutting down, a process it stopped is not blamed."""
    from launch.actions import ExecuteProcess

    actions, context = _compose_actions(
        launch_module,
        monkeypatch,
        robot_yaml=str(REPO_ROOT / "robots/widowx/robot.yaml"),
        hal_mode="sim",
        hal_node_name="openral_hal_widowx",
    )

    def cmd(action: ExecuteProcess) -> str:
        return " ".join("".join(s.perform(context) for s in part) for part in action.cmd)

    (hal_autostart,) = [
        a
        for a in _started_by_the_gate(actions, context)
        if type(a) is ExecuteProcess  # a launch_ros Node subclasses it
        and "lifecycle_autostart.py" in cmd(a)
        and "--node /openral_hal_" in cmd(a)
    ]
    (hal,) = [a for a in actions if getattr(a, "_Node__node_name", None) == "openral_hal_widowx"]

    assert _fire_exit(actions, context, hal_autostart, 0) == 1
    with pytest.raises(RuntimeError, match="FATAL: the HAL autostart exited 1"):
        _fire_exit(actions, context, hal_autostart, 1)
    with pytest.raises(RuntimeError, match="FATAL: the HAL node exited -11"):
        _fire_exit(actions, context, hal, -11)
    context._set_is_shutdown(True)  # type: ignore[attr-defined]  # reason: launch's own setter
    assert _fire_exit(actions, context, hal_autostart, -2) == 1  # matched, blamed nothing
    assert _fire_exit(actions, context, hal, -2) == 1


def test_a_real_hal_that_never_activates_leaves_the_graph_to_the_operator(
    launch_module: object, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """On a real robot the vendor bringup in the graph may be holding the arm: ending it on
    a failed HAL configure is a Safety-WG decision, so nothing watches the HAL there."""
    import yaml
    from launch.actions import ExecuteProcess

    manifest = yaml.safe_load((REPO_ROOT / "robots/makermods_metal/robot.yaml").read_text())
    top = next(s for s in manifest["sensors"] if s["name"] == "top")
    top["deploy_binding"] = {"backend": "ros2_image", "backend_params": {"topic": "/top/image"}}
    robot_yaml = tmp_path / "robot.yaml"
    robot_yaml.write_text(yaml.safe_dump(manifest))
    actions, context = _compose_actions(
        launch_module,
        monkeypatch,
        robot_yaml=str(robot_yaml),
        hal_mode="real",
        hal_node_name="openral_hal_makermods_metal",
    )

    def cmd(action: ExecuteProcess) -> str:
        return " ".join("".join(s.perform(context) for s in part) for part in action.cmd)

    (hal_autostart,) = [
        a
        for a in _started_by_the_gate(actions, context)
        if type(a) is ExecuteProcess
        and "lifecycle_autostart.py" in cmd(a)
        and "--node /openral_hal_" in cmd(a)
    ]
    # The one that looks at every exit, for a vendor's driver: it only takes a note.
    assert _fire_exit(actions, context, hal_autostart, 1) == 1
