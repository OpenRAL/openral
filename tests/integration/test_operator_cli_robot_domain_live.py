"""Live ROS coverage for issue #557: ``openral prompt`` / ``openral estop reset --robot ID``.

A real deploy runs on ``real_domain_id(robot_id)`` with LOCALHOST discovery
(``openral_cli._dds_scope.confine_real_scope``). Run from a fresh terminal — no
``ROS_DOMAIN_ID`` exported, ``ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET`` as ROS's
``setup.bash`` leaves it — both commands used to land on domain 0 and reach
nothing: the prompt was lost and the robot stayed latched. This puts a real
graph on the robot's derived domain (the real ``SafetyPassthroughNode``, which
serves the C++ kernel's ``/openral/estop_reset`` contract, a subscriber on
``/openral/estop_cleared`` and a prompt router on its CLI input) and runs
the real CLI as a subprocess from that fresh environment:

1. without ``--robot`` (the old behaviour) neither reaches the graph;
2. with ``--robot`` but no ``openral_hal_<robot_id>`` on the graph, both refuse
   (exit 3): the derived domain names a graph, not a robot, and ids collide;
3. an exported ``ROS_DOMAIN_ID`` still wins over ``--robot`` and is reported as
   overriding the robot's domain;
4. with ``--robot`` and the robot's HAL node up, the prompt arrives, the kernel
   clears and the kernel publishes its release.

The HAL is represented by its graph identity only: a node named
``openral_hal_<robot_id>`` (what the deploy names it), which also carries the
test's subscribers. Nothing here actuates.

The "wrong" shell domain is ``_OTHER_DOMAIN`` on LOCALHOST rather than a truly
fresh shell's domain 0 on SUBNET: on a shared host (and its LAN) domain 0 is
where every unconfigured test and tool lands, and the first draft of this test
reset a parallel test's kernel there and broadcast ``/openral/estop_cleared``
onto it — the hazard of #557 in miniature.

Gated on ``OPENRAL_TEST_ROS_LIVE=1``, listed in ``scripts/ros_live_tests.sh``.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import pytest
from openral_core import DeployRuntime, RobotDescription, build_robot_manifest
from openral_core.dds_loopback import bind_host_only_graph

_LIVE_ROS = bool(os.getenv("OPENRAL_TEST_ROS_LIVE"))
pytestmark = pytest.mark.skipif(
    not _LIVE_ROS,
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

_REPO = Path(__file__).resolve().parents[2]

#: A real manifest id (robots/ur5e). Its derived domain is what the test listens on.
_ROBOT_ID = "ur5e"

#: The domain the CLI's shell is on when it is not the robot's: in the hash's
#: free range (10-49 minus 42) and no in-tree robot's derived domain.
_OTHER_DOMAIN = "31"


def _wait_until(predicate: Callable[[], object], *, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


def _bind_as_a_deploy_does(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind this process's host-only graph to loopback, as ``confine_real_scope`` does."""
    env = dict(os.environ)
    bind_host_only_graph(env)
    for name, value in env.items():
        if os.environ.get(name) != value:
            monkeypatch.setenv(name, value)


def _terminal_env(domain: str | None) -> dict[str, str]:
    """Another terminal on the robot host: ROS sourced, nothing exported for the deploy.

    ``domain`` is the shell's own ``ROS_DOMAIN_ID`` (``None``: unset). The range is
    ``SUBNET``, what ``setup.bash`` exports; the CLI confines it under ``--robot``.
    """
    env = os.environ.copy()
    for name in (
        "ROS_DOMAIN_ID",
        "ROS_LOCALHOST_ONLY",
        "ROS_STATIC_PEERS",
        "ROS_DISCOVERY_SERVER",
        "OPENRAL_ALLOW_NETWORK_ROS",
        "CYCLONEDDS_URI",
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "SKIP_DEFAULT_XML_FILE",
    ):
        env.pop(name, None)
    env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "SUBNET"
    if domain is not None:
        env["ROS_DOMAIN_ID"] = domain
        env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"  # never onto the LAN
    return env


def _openral(*args: str, domain: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run the real CLI in its own process (its own rclpy context and DDS participant)."""
    return subprocess.run(
        [sys.executable, "-c", "from openral_cli.main import app; app()", *args],
        capture_output=True,
        text=True,
        timeout=90,
        env=_terminal_env(domain),
        check=False,
    )


def _nodes_on(domain: str) -> list[str]:
    """Every node already on ``domain`` (LOCALHOST), seen from a throwaway context."""
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    context = rclpy.Context()
    rclpy.init(context=context, domain_id=int(domain))
    try:
        probe = rclpy.create_node("openral_issue557_probe", context=context)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(probe)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        names = [n for n, _ns in probe.get_node_names_and_namespaces() if n != probe.get_name()]
        executor.shutdown()
        probe.destroy_node()
        return names
    finally:
        rclpy.try_shutdown(context=context)


def test_prompt_and_estop_reset_join_the_robots_derived_domain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("std_srvs.srv")
    pytest.importorskip("openral_msgs.msg")
    from openral_cli._dds_scope import hal_node_name, real_domain_id
    from openral_msgs.msg import EstopCleared, PromptStamped
    from openral_safety.supervisor_node import SafetyPassthroughNode
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.lifecycle import TransitionCallbackReturn
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty

    domain = real_domain_id(_ROBOT_ID)
    # The deploy's graph: the derived domain, host-confined (confine_real_scope).
    monkeypatch.setenv("ROS_DOMAIN_ID", domain)
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    for name in ("ROS_LOCALHOST_ONLY", "ROS_STATIC_PEERS", "ROS_DISCOVERY_SERVER"):
        monkeypatch.delenv(name, raising=False)
    _bind_as_a_deploy_does(monkeypatch)
    # A real ur5e deploy or a concurrent run of this test on this host would be
    # reset by the CLI below; never act on a graph this test did not build.
    for probed in (domain, _OTHER_DOMAIN):
        if occupants := _nodes_on(probed):
            pytest.skip(f"ROS_DOMAIN_ID={probed} is in use on this host: {occupants}")

    rclpy.init()
    safety = SafetyPassthroughNode(node_name="openral_issue557_kernel")
    safety.set_parameters(
        [
            rclpy.parameter.Parameter("n_dof", value=6),
            rclpy.parameter.Parameter("estop_reset_cooldown_s", value=0.0),
        ]
    )
    helper = rclpy.create_node("openral_issue557_helper")
    qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=10,
    )
    prompts: list[str] = []
    cleared: list[int] = []
    router = rclpy.create_node("openral_prompt_router")
    router.create_subscription(
        PromptStamped, "/openral/prompt_in/cli", lambda m: prompts.append(m.text), qos
    )
    helper.create_subscription(
        EstopCleared, "/openral/estop_cleared", lambda _m: cleared.append(1), qos
    )
    estop_pub = helper.create_publisher(Empty, "/openral/estop", 10)
    executor = MultiThreadedExecutor(num_threads=4)
    for node in (safety, helper, router):
        executor.add_node(node)
    stop = threading.Event()

    def _spin() -> None:
        while not stop.is_set():
            executor.spin_once(timeout_sec=0.05)

    spinner = threading.Thread(target=_spin, daemon=True)
    spinner.start()
    hal = None
    try:
        assert safety.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert safety.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert _wait_until(lambda: (estop_pub.publish(Empty()) or True) and safety._estopped), (
            "the e-stop never latched the kernel"
        )

        # 1. Without --robot: the shell's own scope, not the robot's — the trap of #557.
        lost = _openral(
            "prompt", "--discovery-wait-s", "2", "--wait-s", "0.5", "lost", domain=_OTHER_DOMAIN
        )
        assert lost.returncode == 3, lost.stdout + lost.stderr
        assert "no openral_prompt_router" in lost.stderr and "published on" not in lost.stdout
        unreached = _openral(
            "estop", "reset", "--service-timeout-s", "3", "--discovery-wait-s", "1",
            domain=_OTHER_DOMAIN,
        )  # fmt: skip
        assert unreached.returncode == 3, unreached.stdout + unreached.stderr

        # 2. --robot on the right domain, but the robot's HAL is not on it: refused.
        for args in (
            ("prompt", "--robot", _ROBOT_ID, "--discovery-wait-s", "2", "no hal"),
            ("estop", "reset", "--robot", _ROBOT_ID, "--discovery-wait-s", "2"),
        ):
            refused = _openral(*args)
            assert refused.returncode == 3, refused.stdout + refused.stderr
            assert f"{hal_node_name(_ROBOT_ID)} is not on ROS_DOMAIN_ID={domain}" in (
                refused.stderr
            )

        # 3. An exported domain wins over --robot, as it does for the deploy, and
        # the override is said out loud; the robot's HAL is not there, so: refused.
        overridden = _openral(
            "estop", "reset", "--robot", _ROBOT_ID, "--discovery-wait-s", "1",
            domain=_OTHER_DOMAIN,
        )  # fmt: skip
        assert overridden.returncode == 3, overridden.stdout + overridden.stderr
        assert f"ROS_DOMAIN_ID={_OTHER_DOMAIN} (exported, overrides robot" in overridden.stderr
        assert f"'s {domain}" in overridden.stderr, overridden.stderr

        time.sleep(0.5)  # anything sent above would have landed by now
        assert prompts == [] and cleared == [] and safety._estopped is True

        # 4. With --robot and the robot's HAL up: no export needed.
        hal = rclpy.create_node(hal_node_name(_ROBOT_ID))
        executor.add_node(hal)
        sent = _openral("prompt", "--robot", _ROBOT_ID, "--wait-s", "0.5", "pick the red cube")
        assert sent.returncode == 0, sent.stdout + sent.stderr
        assert f"ROS_DOMAIN_ID={domain} (robot '{_ROBOT_ID}')" in sent.stderr, sent.stderr
        assert "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST" in sent.stderr, sent.stderr
        assert _wait_until(lambda: prompts == ["pick the red cube"]), prompts

        reset = _openral("estop", "reset", "--robot", _ROBOT_ID, "--discovery-wait-s", "5")
        assert reset.returncode == 0, reset.stdout + reset.stderr
        assert f"ROS_DOMAIN_ID={domain} (robot '{_ROBOT_ID}')" in reset.stderr, reset.stderr
        assert safety._estopped is False
        assert _wait_until(lambda: len(cleared) > 0), "the clear never reached the graph"
    finally:
        stop.set()
        spinner.join(timeout=5.0)
        executor.shutdown()
        for node in (hal, router, helper, safety):
            if node is not None:
                node.destroy_node()
        rclpy.try_shutdown()


def test_a_bag_recorder_never_stands_for_the_node_a_command_is_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorder on the topic is matched first; the prompt router and the kernel appear later.

    A prompt and a jog step are published once, so publishing for the recorder loses them.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_msgs.msg import JogStep, PromptStamped
    from rclpy.executors import SingleThreadedExecutor

    monkeypatch.setenv("ROS_DOMAIN_ID", _OTHER_DOMAIN)
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    for name in ("ROS_LOCALHOST_ONLY", "ROS_STATIC_PEERS", "ROS_DISCOVERY_SERVER"):
        monkeypatch.delenv(name, raising=False)
    _bind_as_a_deploy_does(monkeypatch)
    if occupants := _nodes_on(_OTHER_DOMAIN):
        pytest.skip(f"ROS_DOMAIN_ID={_OTHER_DOMAIN} is in use on this host: {occupants}")
    rclpy.init()
    executor = SingleThreadedExecutor()
    nodes = [rclpy.create_node("rosbag2_recorder")]
    recorded: list[object] = []
    nodes[0].create_subscription(PromptStamped, "/openral/prompt_in/cli", recorded.append, 10)
    nodes[0].create_subscription(JogStep, "/openral/jog_step", recorded.append, 1)
    executor.add_node(nodes[0])
    try:
        for name, msg_type, topic, args in (
            ("openral_prompt_router", PromptStamped, "/openral/prompt_in/cli", ("prompt", "go")),
            (
                "openral_safety_kernel", JogStep, "/openral/jog_step",
                ("jog", "step", "--session", "ab", "joint1", "0.01"),
            ),
        ):  # fmt: skip
            # Nobody but the recorder: the command says who is missing.
            wait = "--discovery-wait-s" if args[0] == "prompt" else "--wait-s"
            before = len(recorded)
            alone = _openral(args[0], *args[1:], wait, "1", domain=_OTHER_DOMAIN)
            assert alone.returncode == 3 and f" on {topic}" in alone.stderr, alone
            executor.spin_once(timeout_sec=1.0)
            assert len(recorded) == before, "nothing is sent when nobody can act on it"
            heard: list[object] = []
            command = threading.Thread(
                target=_openral,
                args=(args[0], *args[1:], wait, "20"),
                kwargs={"domain": _OTHER_DOMAIN},
            )
            command.start()
            started = time.monotonic()
            while command.is_alive() or time.monotonic() - started < 1.0:
                executor.spin_once(timeout_sec=0.05)
                if time.monotonic() - started > 6.0 and name not in {
                    n.get_name() for n in nodes
                }:  # fmt: skip
                    late = rclpy.create_node(name)
                    late.create_subscription(msg_type, topic, heard.append, 10)
                    executor.add_node(late)
                    nodes.append(late)
            command.join()
            assert len(heard) == 1, f"{name} got {len(heard)} of 1"
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.try_shutdown()


def test_a_named_robots_dashboard_never_acts_on_the_robot_that_shares_its_domain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`openral dashboard --robot openarm` started first, on a graph where another robot is up."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_msgs.msg import PromptStamped, SafetyStatus
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile
    from std_msgs.msg import Empty

    monkeypatch.setenv("ROS_DOMAIN_ID", _OTHER_DOMAIN)
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    for name in ("ROS_LOCALHOST_ONLY", "ROS_STATIC_PEERS", "ROS_DISCOVERY_SERVER"):
        monkeypatch.delenv(name, raising=False)
    _bind_as_a_deploy_does(monkeypatch)
    if occupants := _nodes_on(_OTHER_DOMAIN):
        pytest.skip(f"ROS_DOMAIN_ID={_OTHER_DOMAIN} is in use on this host: {occupants}")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        build_robot_manifest(
            RobotDescription.from_yaml(str(_REPO / "robots/openarm/robot.yaml")),
            DeployRuntime(enable_reasoner=True),
            [],
            bridge_on=False,
            write_controls=False,
            remote_control=False,
        ).model_dump_json()
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    def press(action: str, args: dict[str, object]) -> tuple[int, dict[str, object]]:
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/actions/{action}",
            data=json.dumps({"args": args}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                request, timeout=30
            ) as answer:
                return answer.status, json.load(answer)
        except urllib.error.HTTPError as exc:
            return exc.code, json.load(exc)
        except OSError:
            return 0, {}

    prompts: list[str] = []
    stops: list[object] = []
    env = _terminal_env(_OTHER_DOMAIN)
    env.update(HOME=str(tmp_path), OPENRAL_CACHE_DIR=str(tmp_path))  # not this host's enrolment
    dashboard = subprocess.Popen(
        [
            sys.executable, "-c", "from openral_cli.main import app; app()", "dashboard",
            "--robot", "openarm", "--port", str(port), "--manifest", str(manifest),
        ],
        env=env,
    )  # fmt: skip
    rclpy.init()
    executor = SingleThreadedExecutor()
    nodes = [
        rclpy.create_node(n)
        for n in ("openral_safety_kernel", "openral_hal_makermods_metal", "openral_prompt_router")
    ]
    status_pub = nodes[0].create_publisher(
        SafetyStatus,
        "/openral/safety_status",
        QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL),
    )

    def report() -> None:  # the kernel's: at the latch, then at 1 Hz, with its stop count
        status_pub.publish(SafetyStatus(latched=bool(stops), stop_epoch=100 + len(stops)))

    def on_stop(msg: object) -> None:
        stops.append(msg)
        if len(stops) == 1:
            report()

    nodes[0].create_subscription(Empty, "/openral/estop", on_stop, 10)
    nodes[0].create_timer(1.0, report)
    nodes[1].create_subscription(Empty, "/openral/estop", lambda _m: None, 10)
    nodes[2].create_subscription(
        PromptStamped, "/openral/prompt_in/dashboard", lambda m: prompts.append(m.text), 10
    )
    for node in nodes:
        executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        assert _wait_until(lambda: press("prompt", {"text": "early"})[0] != 0, timeout_s=60)
        status, body = press("prompt", {"text": "not yours"})
        assert (status, prompts) == (503, []), body
        assert "openral_hal_openarm is not on" in str(body["error"])
        assert "openral_hal_makermods_metal" in str(body["error"])
        status, body = press("estop", {})
        assert status == 503 and body["missing"] == ["openral_hal_openarm"], body
        assert _wait_until(lambda: bool(stops)), "the stop goes out all the same"

        hal = rclpy.create_node("openral_hal_openarm")  # the robot comes up later
        hal.create_subscription(Empty, "/openral/estop", lambda _m: None, 10)
        nodes.append(hal)
        executor.add_node(hal)
        assert _wait_until(lambda: press("estop", {})[0] == 200, timeout_s=15)
        status, body = press("estop", {})
        assert (status, body["acknowledged"]) == (200, True), body
        assert press("prompt", {"text": "go"})[0] == 200
        assert _wait_until(lambda: prompts == ["go"]), prompts
    finally:
        dashboard.terminate()
        dashboard.wait(timeout=20)
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.try_shutdown()
