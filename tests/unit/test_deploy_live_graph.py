"""What a new deploy does about a graph it finds running, and about another deploy.

``test_orphan_sweep_scope.py`` has the sweep itself: whose processes it ends and in which order.
Real processes with the command lines and environments of a deploy's nodes.
"""

from __future__ import annotations

import contextlib
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

#: This run's own ROS domain: another run on this machine may be at the same test.
_DOMAIN = str(110 + os.getpid() % 100)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the sweep reads /proc")


# --- what a new deploy may do to a graph it finds running ---

_CLI = """
import os, sys
from openral_cli import deploy_sim
sys.exit(deploy_sim._run_launch(
    [sys.executable, "-c", {node!r}, {up!r}, "openral_safety_kernel/safety_kernel_node"],
    {{**os.environ, "ROS_DOMAIN_ID": {domain!r}, "OPENRAL_DEPLOY_GRAPH_ROOT": {root!r}}}))
"""
#: Says when it runs, and which signal ended it.
_NODE = """
import signal, sys, time
def end(signum, _frame):
    open(sys.argv[1] + ".got", "w").write(str(signum)); sys.exit(0)
signal.signal(signal.SIGINT, end)
open(sys.argv[1], "w").write("up")
time.sleep(60)
"""


def _until(ready: Path, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not ready.is_file():
        assert time.monotonic() < deadline, f"no {ready.name}"
        time.sleep(0.05)


def _env(root: Path) -> dict[str, str]:
    return {"ROS_DOMAIN_ID": _DOMAIN, "OPENRAL_DEPLOY_GRAPH_ROOT": str(root)}


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch) -> Path:
    """This checkout, on a domain no graph of this host runs on: what a new deploy sweeps."""
    from openral_cli import deploy_sim

    monkeypatch.setenv("ROS_DOMAIN_ID", _DOMAIN)
    monkeypatch.delenv("OPENRAL_SKIP_ORPHAN_REAP", raising=False)
    return deploy_sim.repo_root_from(Path(deploy_sim.__file__))


def _node(
    root: Path,
    up: Path,
    source: str = _NODE,
    name: str = "openral_safety_kernel/safety_kernel_node",
) -> subprocess.Popen[bytes]:
    node = subprocess.Popen(
        [sys.executable, "-c", source, str(up), name], env={**os.environ, **_env(root)}
    )
    _until(up)
    return node


@pytest.fixture
def deploy(tmp_path: Path) -> Iterator[subprocess.Popen[bytes]]:
    """A running ``openral deploy run``, as far as its command line goes."""
    (tmp_path / "openral").write_text("import time; time.sleep(60)")
    running = subprocess.Popen([sys.executable, str(tmp_path / "openral"), "deploy", "run"])
    _until(Path(f"/proc/{running.pid}/cmdline"))
    while b"deploy" not in Path(f"/proc/{running.pid}/cmdline").read_bytes():
        time.sleep(0.01)
    yield running
    running.kill()
    running.wait()


def test_a_second_deploy_refuses_a_running_one_and_touches_nothing(
    tmp_path: Path, checkout: Path
) -> None:
    """The start-up sweep SIGKILLed a live robot's kernel and HAL, then took its place."""
    from openral_cli import deploy_sim
    from openral_core.exceptions import ROSConfigError

    up = tmp_path / "up"
    cli = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _CLI.format(node=_NODE, up=str(up), domain=_DOMAIN, root=str(checkout)),
        ]
    )
    try:
        _until(up)
        with pytest.raises(ROSConfigError, match=rf"robot's graph \(pid {cli.pid}\)"):
            deploy_sim._reap_orphans_with_log()
        # Nor does the sweep at the end of another deploy, which started at the same moment.
        assert deploy_sim._kill_orphan_openral_graph_processes(_env(checkout)) == 0
        with pytest.raises(subprocess.TimeoutExpired):
            cli.wait(timeout=0.5)
        assert not (tmp_path / "up.got").exists()
    finally:
        cli.send_signal(signal.SIGINT)
        assert cli.wait(timeout=30) == 0
    assert (tmp_path / "up.got").read_text() == str(int(signal.SIGINT))


@pytest.mark.parametrize("how", ["script", "module", "file", "prompt"])
def test_a_running_deploy_of_an_older_version_is_refused_too(
    tmp_path: Path, checkout: Path, how: str
) -> None:
    """It did not tag its graph, which so passed for a crash's leftover and was ended. Once its
    command is gone, it is one."""
    from openral_cli import deploy_sim
    from openral_core.exceptions import ROSConfigError

    up = tmp_path / "up"
    argv = [sys.executable, "-c", _LAUNCH, str(up), _NODE, "x/lib/openral_hal_node/hal",
            "deploy_e2e.launch.py"]  # fmt: skip
    old = f"import subprocess; subprocess.run({argv!r}, start_new_session=True)"
    if how in ("script", "prompt"):
        (tmp_path / "openral").write_text(old)
        command = [str(tmp_path / "openral")]
    else:
        (tmp_path / "openral_cli").mkdir()
        (tmp_path / "openral_cli/__init__.py").touch()
        (tmp_path / "openral_cli/main.py").write_text(old)
        module = ["-m", "openral_cli.main"]
        command = module if how == "module" else [str(tmp_path / "openral_cli/main.py")]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | _env(checkout)
    cli = subprocess.Popen(
        [sys.executable, *command, *(["deploy", "run"] if how != "prompt" else [])],
        env=env,
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
    )
    try:
        _until(up)
        with pytest.raises(ROSConfigError, match=rf"\(pid {cli.pid}\).*`kill -INT {cli.pid}`"):
            deploy_sim._reap_orphans_with_log()
        assert deploy_sim._kill_orphan_openral_graph_processes(_env(checkout)) == 0
        assert cli.poll() is None and not (tmp_path / "up.got").exists()
        cli.kill()
        cli.wait()
        hold = deploy_sim._reap_orphans_with_log()
        assert hold is not None
        hold.close()
        assert (tmp_path / "up.got").read_text() == str(int(signal.SIGINT))
    finally:
        cli.kill()
        cli.wait()
        deploy_sim._kill_orphan_openral_graph_processes(_env(checkout))


#: Process 1 of a container: an older ``openral deploy``. Beside it, a new one starts.
_FIRST_PROCESS = """
import os, pathlib, subprocess, sys, time
assert os.getpid() == 1
launch = subprocess.Popen({argv!r}, start_new_session=True)
while not pathlib.Path({up!r}).is_file(): time.sleep(0.05)
subprocess.run([sys.executable, "-c", {new!r}])
print("launch", "runs" if launch.poll() is None else "ended")
"""


def test_a_running_older_deploy_that_is_process_1_is_refused_too(
    tmp_path: Path, checkout: Path
) -> None:
    from openral_core.exceptions import ROSConfigError

    container = ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--mount-proc",
                 "--kill-child"]  # fmt: skip
    if (
        shutil.which("unshare") is None
        or subprocess.run([*container, "true"], check=False).returncode
    ):
        pytest.skip("this machine gives an ordinary user no pid namespace")
    up = tmp_path / "up"
    argv = [sys.executable, "-c", _LAUNCH, str(up), _NODE, "x/lib/openral_hal_node/hal",
            "deploy_e2e.launch.py"]  # fmt: skip
    new = "from openral_cli import deploy_sim as d; d._reap_orphans_with_log()"
    (tmp_path / "openral").write_text(_FIRST_PROCESS.format(argv=argv, up=str(up), new=new))
    done = subprocess.run(
        [*container, sys.executable, str(tmp_path / "openral"), "deploy", "run"],
        env={**os.environ, **_env(checkout)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=100,
        check=False,
    )
    assert "launch runs" in done.stdout, done.stderr[-2000:]
    assert ROSConfigError.__name__ in done.stderr and "(pid 1)" in done.stderr
    assert not (tmp_path / "up.got").exists()


def test_the_way_out_names_only_a_running_deploy(deploy: subprocess.Popen[bytes]) -> None:
    """And says first what every end of a graph does to a raised arm."""
    from openral_cli import deploy_sim

    said = deploy_sim._way_out(deploy.pid)
    assert said.index("support the arm and its load first") < said.index("`kill -INT")
    assert f"`kill -INT {deploy.pid}`" in said
    for pid in (0, 1 << 30, os.getpid()):  # in another container, gone, another program
        assert "kill" not in deploy_sim._way_out(pid)


def _nodes_of(root: Path, tmp_path: Path, **sources: str) -> dict[str, subprocess.Popen[bytes]]:
    names = {
        "launch": "deploy_e2e.launch.py",
        "hal": "install/lib/openral_hal_node/hal",
        "kernel": "openral_safety_kernel/safety_kernel_node",
        "forwarder": "openral_human_estop/forwarder_node.py",
        "deadman": "openral_safety_watchdog/deadman_watchdog_node.py",
        "estop": "openral_safety_watchdog/hardware_estop_node.py",
    }
    return {n: _node(root, tmp_path / n, source, names[n]) for n, source in sources.items()}


def _end(nodes: dict[str, subprocess.Popen[bytes]]) -> None:
    for node in nodes.values():
        node.kill()
        node.wait()


def test_after_a_crash_only_the_robots_driver_is_asked_and_the_kernel_never_is(
    tmp_path: Path, checkout: Path
) -> None:
    """A safety kernel takes SIGINT for a normal end, and records one: the next start was free
    (F1). The launch would have passed one on to it, so it does not hear one either."""
    from openral_cli import deploy_sim

    nodes = _nodes_of(checkout, tmp_path, launch=_NODE, hal=_NODE, kernel=_NODE, forwarder=_NODE)
    try:
        hold = deploy_sim._reap_orphans_with_log()
        assert hold is not None
        hold.close()
        ends = {n: p.wait(timeout=5) for n, p in nodes.items()}
        assert ends == {"launch": -9, "hal": 0, "kernel": -9, "forwarder": -9}
        assert [p.name for p in tmp_path.glob("*.got")] == ["hal.got"]
    finally:
        _end(nodes)


def test_what_can_stop_the_robot_outlives_its_driver(tmp_path: Path) -> None:
    from openral_cli import deploy_sim

    nodes = _nodes_of(tmp_path, tmp_path, kernel=_NODE, forwarder=_NODE, deadman=_NODE, estop=_NODE)
    # The driver takes a second to let go, and then writes who else still runs.
    states = (
        f"[open(f'/proc/{{p}}/stat').read().split()[2] for p in {[n.pid for n in nodes.values()]}]"
    )
    slow = _NODE.replace("def end(signum, _frame):", "def end(*_):\n    time.sleep(1.0)")
    slow = slow.replace("str(signum)", f"''.join({states})")
    nodes |= _nodes_of(tmp_path, tmp_path, hal=slow)
    try:
        assert deploy_sim._stop_leftover_graph(_env(tmp_path), grace_s=5.0) == 5
        assert (tmp_path / "hal.got").read_text() == "SSSS"
        assert {n: p.wait(5) for n, p in nodes.items()} == dict.fromkeys(nodes, -9) | {"hal": 0}
    finally:
        _end(nodes)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_an_interrupted_clean_up_still_ends_the_old_graph_in_order(
    tmp_path: Path, signum: signal.Signals
) -> None:
    """The old launch stayed halted, and nobody read what the old kernel and HAL wrote."""
    nodes = _nodes_of(tmp_path, tmp_path, launch=_NODE, kernel=_NODE)
    # The driver takes its time, and then writes whether the kernel still runs.
    state = f"open('/proc/{nodes['kernel'].pid}/stat').read().split()[2]"
    slow = _NODE.replace(
        "def end(signum, _frame):",
        "def end(signum, _frame):\n    open(sys.argv[1] + '.asked', 'w').close(); time.sleep(1.5)",
    ).replace("str(signum)", state)
    nodes |= _nodes_of(tmp_path, tmp_path, hal=slow)
    code = f"from openral_cli import deploy_sim as d; d._stop_leftover_graph({_env(tmp_path)!r})"
    cli = subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.PIPE)
    try:
        _until(tmp_path / "hal.asked")
        cli.send_signal(signum)
        _out, said = cli.communicate(timeout=30)
        assert cli.returncode == -signum and b"first the old deploy is ended" in said
        assert {n: p.wait(5) for n, p in nodes.items()} == {"launch": -9, "kernel": -9, "hal": 0}
        assert (tmp_path / "hal.got").read_text() == "S"
        assert not (tmp_path / "kernel.got").exists()
    finally:
        cli.kill()
        _end(nodes)


#: A driver whose main thread has ended: ``/proc/<pid>/cmdline`` is empty, and it drives on.
_HEADLESS = """
import ctypes, sys, threading, time
threading.Thread(target=lambda: time.sleep(60)).start()
open(sys.argv[1], "w").write("up")
ctypes.CDLL(None).syscall({exit}, 0)
"""


@pytest.mark.parametrize("driver", ["by hand", "vendor", "main thread ended"])
def test_no_start_and_no_loss_of_the_kernel_while_a_driver_lives(
    tmp_path: Path, driver: str
) -> None:
    """The kernel was ended under a driver the clean-up did not know, and the start went on."""
    from openral_cli import deploy_sim
    from openral_core.exceptions import ROSConfigError

    nodes = _nodes_of(tmp_path, tmp_path, kernel=_NODE)
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENRAL_")}
    env["ROS_DOMAIN_ID"] = _DOMAIN
    if driver == "main thread ended":
        if platform.machine() != "x86_64":
            pytest.skip("the number of the exit call is x86_64's")
        argv = ["-c", _HEADLESS.format(exit=60), str(tmp_path / "up"), "x/lib/openral_hal_node/hal"]
        env |= {**_env(tmp_path), "OPENRAL_DEPLOY_OWNER": _owner(os.getpid())}
    else:
        name = (
            "openral_hal_node/hal"
            if driver == "by hand"
            else ("controller_manager/ros2_control_node")
        )
        program = tmp_path / "lib" / name
        program.parent.mkdir(parents=True)
        program.write_text(_NODE)
        argv = [str(program), str(tmp_path / "up")]
    left = subprocess.Popen([sys.executable, *argv], env=env)
    try:
        _until(tmp_path / "up")
        if driver == "main thread ended":
            # Its deploy runs (this one, which is no other): it must be found, and ended.
            deploy_sim._stop_leftover_graph(_env(tmp_path), grace_s=0.5)
            assert left.wait(timeout=5) == -9 and nodes["kernel"].wait(timeout=5) == -9
            return
        with pytest.raises(ROSConfigError, match=str(left.pid)):
            deploy_sim._stop_leftover_graph(_env(tmp_path), grace_s=0.5)
        assert left.poll() is None and nodes["kernel"].poll() is None
    finally:
        _end({**nodes, "left": left})


def test_a_driver_of_a_running_deploy_counts_though_its_main_thread_ended(
    tmp_path: Path, deploy: subprocess.Popen[bytes]
) -> None:
    """Its owner was read from ``/proc/<pid>/environ``, which is empty then: it was killed."""
    from openral_cli import deploy_sim
    from openral_core.exceptions import ROSConfigError

    if platform.machine() != "x86_64":
        pytest.skip("the number of the exit call is x86_64's")
    argv = [sys.executable, "-c", _HEADLESS.format(exit=60), str(tmp_path / "up"),
            "x/lib/openral_hal_node/hal"]  # fmt: skip
    env = {**os.environ, **_env(tmp_path), "OPENRAL_DEPLOY_OWNER": _owner(deploy.pid)}
    hal = subprocess.Popen(argv, env=env)
    try:
        _until(tmp_path / "up")
        while Path(f"/proc/{hal.pid}/cmdline").read_bytes():
            time.sleep(0.01)
        with pytest.raises(ROSConfigError, match=rf"\(pid {deploy.pid}\)"):
            deploy_sim._stop_leftover_graph(_env(tmp_path), grace_s=0.5)
        assert deploy_sim._kill_orphan_openral_graph_processes(_env(tmp_path)) == 0
        assert hal.poll() is None
    finally:
        hal.kill()
        hal.wait()


#: ``ros2 launch`` as far as Ctrl-C goes (ros2launch's ``--noninteractive`` default and launch's
#: ``ExecuteLocal``): its node, in its own process group, gets SIGINT from it unless stdin is a
#: terminal, and SIGTERM 5 s later.
_LAUNCH = """
import signal, subprocess, sys, time
node = subprocess.Popen([sys.executable, "-c", sys.argv[2], sys.argv[1], sys.argv[3]])
def stop(*_):
    if not sys.stdin.isatty():
        node.send_signal(signal.SIGINT)
    try:
        node.wait(5)
    except subprocess.TimeoutExpired:
        node.terminate()
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
while True: time.sleep(0.1)
"""


@pytest.mark.parametrize("ends", ["ctrl-c", "crash"])
def test_a_deploy_typed_on_a_terminal_passes_its_stop_to_the_nodes_at_once(
    tmp_path: Path, ends: str
) -> None:
    """After a crash they heard nothing for 5 s, and ended by SIGTERM."""
    from openral_cli import deploy_sim

    up = tmp_path / "up"
    argv = [sys.executable, "-c", _LAUNCH, str(up), _NODE, "x/lib/openral_hal_node/hal",
            "deploy_e2e.launch.py"]  # fmt: skip
    env = {**os.environ, **_env(tmp_path)}
    main, terminal = os.openpty()
    code = f"from openral_cli import deploy_sim; deploy_sim._run_launch({argv!r}, {env!r})"
    cli = subprocess.Popen([sys.executable, "-c", code], stdin=terminal)
    try:
        _until(up)
        if ends == "ctrl-c":
            cli.send_signal(signal.SIGINT)
        else:
            cli.kill()
            cli.wait()
            assert deploy_sim._stop_leftover_graph(_env(tmp_path)) == 2
        cli.wait(timeout=30)
        assert (tmp_path / "up.got").read_text() == str(int(signal.SIGINT))
    finally:
        cli.kill()
        cli.wait()
        deploy_sim._kill_orphan_openral_graph_processes(_env(tmp_path))
        os.close(main)
        os.close(terminal)


# --- two deploys started in the same moment ---


@pytest.mark.parametrize("ending", ["close", "sigkill"])
def test_one_ros_domain_is_held_by_one_deploy(checkout: Path, tmp_path: Path, ending: str) -> None:
    """Both saw no leftover and an empty graph, and both kernels then ran on one domain."""
    from openral_cli import deploy_sim
    from openral_core.exceptions import ROSConfigError

    (tmp_path / "openral").write_text(
        "import sys; from openral_cli import deploy_sim as d; h = d._reap_orphans_with_log();"
        "print('held', flush=True); sys.stdin.readline(); h.close();"
        "print('open', flush=True); sys.stdin.readline()"
    )
    first = subprocess.Popen(
        [sys.executable, str(tmp_path / "openral"), "deploy", "run"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert first.stdin is not None and first.stdout is not None
    try:
        assert first.stdout.readline() == "held\n"
        with pytest.raises(
            ROSConfigError, match=rf"\(its pid: {first.pid}\).*`kill -INT {first.pid}`"
        ):
            deploy_sim._reap_orphans_with_log()
        # Another domain is another graph.
        other = deploy_sim._hold_ros_domain({"ROS_DOMAIN_ID": "94"})
        assert other is not None
        other.close()
        if ending == "close":
            first.stdin.write("\n")
            first.stdin.flush()
            assert first.stdout.readline() == "open\n"
        else:
            first.kill()
            first.wait()
        mine = deploy_sim._reap_orphans_with_log()
        assert mine is not None
        mine.close()
    finally:
        first.kill()
        first.wait()
        first.stdin.close()
        first.stdout.close()


@pytest.mark.parametrize("spelling", [f"0{int(_DOMAIN):o}", f"0x{int(_DOMAIN):x}", f" {_DOMAIN} "])
def test_a_ros_domain_is_the_one_ros_reads(tmp_path: Path, spelling: str) -> None:
    """rcl takes ROS_DOMAIN_ID as C does: 0156 is 110. As text they were two domains."""
    from openral_cli import deploy_sim
    from openral_core.exceptions import ROSConfigError

    hold = deploy_sim._hold_ros_domain({"ROS_DOMAIN_ID": _DOMAIN})
    assert hold is not None
    try:
        with pytest.raises(ROSConfigError, match="set another ROS_DOMAIN_ID"):
            deploy_sim._hold_ros_domain({"ROS_DOMAIN_ID": spelling})
    finally:
        hold.close()
    kernel = _node(tmp_path, tmp_path / "up")
    try:
        assert deploy_sim._kill_orphan_openral_graph_processes(
            {**_env(tmp_path), "ROS_DOMAIN_ID": spelling}
        )
    finally:
        kernel.kill()
        kernel.wait()


def test_the_hold_lasts_as_long_as_the_launch(checkout: Path) -> None:
    from openral_cli import deploy_sim

    second = (
        "from openral_cli import deploy_sim as d; from openral_core.exceptions import *\n"
        "try: d._reap_orphans_with_log()\nexcept ROSConfigError: raise SystemExit(7)"
    )
    argv = [sys.executable, "-c", second]
    env = {**os.environ, "ROS_DOMAIN_ID": _DOMAIN}
    hold = deploy_sim._reap_orphans_with_log()
    assert deploy_sim._run_launch(argv, env, holds=[hold]) == 7
    assert deploy_sim._run_launch(argv, env) == 0


@pytest.mark.parametrize("command", ["sim", "run"])
def test_a_start_that_a_later_step_refuses_keeps_no_domain(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """At the prompt the next start was refused, with the prompt's own pid."""
    import typer
    from openral_cli import deploy_sim
    from openral_cli.main import app
    from openral_core.exceptions import ROSConfigError
    from typer.testing import CliRunner

    def refuse(**_kw: object) -> None:
        with pytest.raises(ROSConfigError):  # it is held by now
            deploy_sim._hold_ros_domain({"ROS_DOMAIN_ID": _DOMAIN})
        raise typer.Exit(code=5)

    monkeypatch.setattr(deploy_sim, "_preflight_palette_deps", refuse)
    monkeypatch.setattr(deploy_sim, "assert_ros2_packages_discoverable", lambda *_a: None)
    monkeypatch.setattr(deploy_sim, "_preflight_scene_assets", lambda *_a: None)
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/true")
    scene = checkout / "scenes/deploy/openarm_tabletop.yaml"
    kept: object  # with its traceback, and so the frames of the refused start
    if command == "sim":
        kept = CliRunner().invoke(app, ["deploy", "sim", "--config", str(scene)])
        assert kept.exit_code == 5, kept.output
    else:
        invocation = deploy_sim.resolve_launch_invocation(
            config=scene, robot_override=None, dashboard_port=4318, reset_to_pose_service=None,
            hal_param_overrides=None,
        )  # fmt: skip
        with pytest.raises(typer.Exit) as kept:
            deploy_sim.run_launch_invocation(invocation)
    hold = deploy_sim._hold_ros_domain({"ROS_DOMAIN_ID": _DOMAIN})
    assert hold is not None and kept is not None
    hold.close()


# --- a graph of the same robot, wherever it runs ---

_HAL = "/lib/openral_hal_node/openral_hal_node --ros-args -r __node:=openral_hal_{robot}"
_KERNEL = "/lib/openral_safety_kernel/safety_kernel_node"
_LAUNCHES = "ros2 launch openral_rskill_ros deploy_e2e.launch.py hal_node_name:=openral_hal_{robot}"

#: Its environment cannot be read by an ordinary user, as if it ran under another one.
_HIDDEN = "import ctypes; ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\n"


@pytest.fixture
def graph(tmp_path: Path) -> Iterator[Callable[..., subprocess.Popen[bytes]]]:
    """Starts one process of a graph, in a session of its own, as a deploy's launch does.

    ``args``: the program's path, which is made below ``tmp_path``, and its arguments.
    """
    running: list[subprocess.Popen[bytes]] = []

    def start(args: str, *, source: str = _NODE, **env: str) -> subprocess.Popen[bytes]:
        up = tmp_path / f"up{len(running)}"
        path, *rest = args.split()
        program = tmp_path / str(len(running)) / path.lstrip("/")
        program.parent.mkdir(parents=True)
        program.write_text(source)
        kept = {k: v for k, v in os.environ.items() if not k.startswith(("OPENRAL_", "OTEL_"))}
        # A domain of its own, and another checkout: nothing of the sweep at the start sees it.
        env = {**kept, "ROS_DOMAIN_ID": "34", "OPENRAL_DEPLOY_GRAPH_ROOT": str(tmp_path), **env}
        running.append(
            subprocess.Popen(
                [sys.executable, str(program), str(up), *rest],
                env={k: v for k, v in env.items() if v},
                start_new_session=True,
            )
        )
        _until(up)
        return running[-1]

    yield start
    for p in running:
        p.kill()
        p.wait()


def _nodes(serial: str, mode: str = "hardware") -> str:
    """What the launch file gives every node (``_run_resource_attrs``)."""
    return f"openral.run.id=1,openral.run.mode={mode},openral.unit.serial={serial}"


def _typed(said: str) -> list[str]:
    """The commands that a refusal gives a person to type."""
    return re.findall(r"^  (kill [-\w ;]*\w)", said, re.M)


def _start(robot: str = "testarm", serial: str = "SN-1") -> None:
    from openral_cli import deploy_sim

    deploy_sim._refuse_second_graph_of_robot(robot, serial)


@pytest.mark.parametrize(
    ("args", "env"),
    [
        (_HAL.format(robot="testarm"), {"OTEL_RESOURCE_ATTRIBUTES": _nodes("SN-1")}),
        # The launch, before it has started a node: it has no serial yet.
        (_LAUNCHES.format(robot="testarm") + " hal_mode:=real", {}),
        (_KERNEL, {"OPENRAL_DEPLOY_ROBOT": "real:testarm"}),
        (_KERNEL, {"OTEL_RESOURCE_ATTRIBUTES": _nodes("SN-1")}),  # left by an older version
        # Started by hand, by no deploy.
        (_HAL.format(robot="testarm"), {"OPENRAL_DEPLOY_GRAPH_ROOT": ""}),
    ],
    ids=["hal", "launch", "kernel", "older kernel", "by hand"],
)
def test_a_real_robot_does_not_start_beside_a_graph_of_it_on_another_domain(
    args: str, env: dict[str, str], graph: Callable[..., subprocess.Popen[bytes]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    from openral_core.exceptions import ROSConfigError

    left = graph(args, **env)
    monkeypatch.setenv("OPENRAL_SKIP_ORPHAN_REAP", "1")  # skips the sweep, never this
    with pytest.raises(ROSConfigError, match="Nothing was stopped") as refused:
        _start()
    said = str(refused.value)
    assert f"process group {left.pid} (" in said and "ROS_DOMAIN_ID=34" in said
    by_hand = env.get("OPENRAL_DEPLOY_GRAPH_ROOT") == ""
    hal, commands = "openral_hal_node" in args, _typed(said)
    if by_hand:
        assert commands == [f"kill -INT {left.pid}", f"kill -9 {left.pid}"]
    else:
        # As the clean-up: a SIGINT to the kernel, or to its launch, would clear its stop record.
        assert commands == [f"kill -INT {left.pid}"] * hal + [f"kill -9 -- -{left.pid}"]
    assert said.index("support the arm and its load first") < said.index(commands[0])
    if len(commands) == 2:
        assert said.index("hardware stop first") < said.index("kill -9")
    assert left.poll() is None
    # What it advises works.
    subprocess.run(["bash", "-c", commands[0]], check=True)
    left.wait(timeout=10)
    _start()


def test_a_leftover_that_does_not_say_whose_it_is_gets_no_command(
    graph: Callable[..., subprocess.Popen[bytes]],
) -> None:
    """It is refused, but it may be another robot's: a person looks at it first."""
    from openral_core.exceptions import ROSConfigError

    left = graph(_KERNEL)
    with pytest.raises(ROSConfigError, match="Nothing was stopped") as refused:
        _start()
    said = str(refused.value)
    assert f"pid {left.pid} (safety_kernel_node)" in said and "kill" not in said
    assert f"`ps -o pid,user,lstart,args -p {left.pid}`" in said


def _owner(pid: int) -> str:
    from openral_cli._launch_guard import _stat

    stat = _stat(pid)
    assert stat is not None
    return f"{pid}:{stat[1]}"


def test_a_graph_whose_deploy_still_runs_is_ended_there(
    graph: Callable[..., subprocess.Popen[bytes]], deploy: subprocess.Popen[bytes]
) -> None:
    from openral_core.exceptions import ROSConfigError

    graph(_HAL.format(robot="testarm"), OPENRAL_DEPLOY_OWNER=_owner(deploy.pid))
    with pytest.raises(ROSConfigError, match=f"or `kill -INT {deploy.pid}`") as refused:
        _start()
    said = str(refused.value)
    assert said.index("support the arm and its load first") < said.index("kill -INT")


def test_a_graph_cannot_have_any_process_ended_by_naming_it_its_deploy(
    graph: Callable[..., subprocess.Popen[bytes]],
) -> None:
    from openral_core.exceptions import ROSConfigError

    graph(_HAL.format(robot="testarm"), OPENRAL_DEPLOY_OWNER=_owner(os.getppid()))
    with pytest.raises(ROSConfigError, match="Nothing was stopped") as refused:
        _start()
    assert "kill" not in str(refused.value)


def test_a_leftover_below_another_robots_deploy_is_not_that_deploys(tmp_path: Path) -> None:
    """The refusal named the other robot's deploy, and said to end it."""
    from openral_core.exceptions import ROSConfigError

    up, hal = tmp_path / "up", tmp_path / "lib/openral_hal_node/hal"
    hal.parent.mkdir(parents=True)
    pid = f"import os; open({str(tmp_path / 'pid')!r}, 'w').write(str(os.getpid()))"
    hal.write_text(pid + _NODE)
    argv = [sys.executable, str(hal), str(up), *_HAL.format(robot="testarm").split()[1:]]
    env = {**os.environ, **_env(tmp_path), "OPENRAL_DEPLOY_OWNER": "1:0", "OPENRAL_UNIT_SERIAL": ""}
    # Its own deploy is dead, and this one took it in, as process 1 of a container does.
    (tmp_path / "openral").write_text(
        f"import subprocess; subprocess.run({argv!r}, env={env!r}, start_new_session=True)"
    )
    other = subprocess.Popen([sys.executable, str(tmp_path / "openral"), "deploy", "run"])
    try:
        _until(up)
        with pytest.raises(ROSConfigError, match="no `openral deploy` stops it any more") as said:
            _start()
        assert str(other.pid) not in str(said.value)
    finally:
        with contextlib.suppress(OSError):
            os.kill(int((tmp_path / "pid").read_text()), signal.SIGKILL)
        other.kill()
        other.wait()


def test_a_deploy_that_ended_at_a_prompt_that_lives_on_does_not_count_as_running(
    tmp_path: Path,
) -> None:
    """The tag was the prompt's pid: until someone left it, no other deploy could start."""
    from openral_cli import deploy_sim

    up = tmp_path / "up"
    node = [sys.executable, "-c", _NODE, str(up), "openral_safety_kernel/safety_kernel_node"]
    launch = f"import subprocess; subprocess.Popen({node!r}, start_new_session=True)"
    env = {**os.environ, **_env(tmp_path)}
    (tmp_path / "openral").write_text(
        "import sys; from openral_cli import deploy_sim as d; "
        f"d._run_launch([sys.executable, '-c', {launch!r}], {env!r});"
        "print('over', flush=True); sys.stdin.readline()"
    )
    prompt = subprocess.Popen(
        [sys.executable, str(tmp_path / "openral")],
        env={**env, "OPENRAL_SKIP_ORPHAN_REAP": "1"},  # so that a part of it stays
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert prompt.stdout is not None and prompt.stdout.readline() == "over\n"
        _until(up)
        assert deploy_sim._stop_leftover_graph(_env(tmp_path), grace_s=0.5) == 1
        assert prompt.poll() is None
    finally:
        prompt.communicate("\n")
        deploy_sim._kill_orphan_openral_graph_processes(_env(tmp_path))


#: A deploy's check as an ordinary user, who cannot read what others run with.
_AS_USER = "from openral_cli import deploy_sim as d; d._refuse_second_graph_of_robot('testarm', '')"


def _start_as_user() -> subprocess.CompletedProcess[str]:
    argv = [sys.executable, "-c", _AS_USER]
    if os.getuid() == 0:  # without the rights that let root read it all the same
        argv = ["setpriv", "--bounding-set=-all", *argv]
        if shutil.which("setpriv") is None:
            pytest.skip("no setpriv to give root's rights up with")
    env = {**os.environ, "COLUMNS": "2000"}
    return subprocess.run(argv, env=env, capture_output=True, text=True, check=False)


@pytest.mark.parametrize(
    "args",
    [
        "/lib/robot_state_publisher/robot_state_publisher --ros-args -r "
        "__node:=robot_state_publisher",
        "/lib/nav2_controller/controller_server --ros-args",
        "/lib/openral_hal_node/lifecycle_node.py --ros-args",
    ],
)
def test_another_users_node_that_no_deploy_started_is_printed_and_blocks_nothing(
    args: str, graph: Callable[..., subprocess.Popen[bytes]]
) -> None:
    """A vendor's ``robot_state_publisher`` service kept every robot on its computer from starting,
    and the advice was to kill it."""
    other = graph(args, source=_HIDDEN + _NODE)
    done = _start_as_user()
    # Another graph on this machine, of another test run, may be refused; this one is not.
    assert str(other.pid) not in done.stderr
    name = Path(args.split(maxsplit=1)[0]).name
    assert f"pid {other.pid} ({name}" in done.stdout and "kill" not in done.stdout


@pytest.mark.parametrize("args", [_HAL.format(robot="testarm"), _KERNEL], ids=["hal", "kernel"])
def test_another_users_graph_of_this_robot_is_refused(
    args: str, graph: Callable[..., subprocess.Popen[bytes]]
) -> None:
    other = graph(args, source=_HIDDEN + _NODE)
    done = _start_as_user()
    assert "ROSConfigError" in done.stderr and f"process group {other.pid} (" in done.stderr
    # Its group may hold more than the graph: nothing readable says that a deploy started it.
    assert f"-- -{other.pid}" not in done.stderr
    assert (f"kill -INT {other.pid}" in done.stderr) == ("hal" in args)
    see = f"`sudo cat /proc/{other.pid}/environ | tr '\\0' '\\n' | grep OPENRAL_DEPLOY_ROBOT`"
    assert (see in done.stderr) == (args == _KERNEL)
    (text,) = re.findall(rf"(?:, |: )pid {other.pid} \(.*", done.stderr) or [""]
    if args == _KERNEL:
        assert "ask " in text and "this robot does not start beside it" in text


#: Process 1 of a container: a launch typed by hand. Beside it run its HAL and another program.
_BY_HAND = """
import os, pathlib, subprocess, sys, time
assert os.getpid() == 1
subprocess.Popen({hal!r}); subprocess.Popen(["sleep", "50"])
while not pathlib.Path({up!r}).is_file(): time.sleep(0.05)
subprocess.run([sys.executable, "-c", {new!r}])
"""


@pytest.mark.parametrize("with_hal", [True, False])
def test_the_command_never_reaches_a_whole_container(tmp_path: Path, with_hal: bool) -> None:
    """``kill -INT -1`` is no group: it is every process there is."""
    container = ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--mount-proc",
                 "--kill-child"]  # fmt: skip
    if (
        shutil.which("unshare") is None
        or subprocess.run([*container, "true"], check=False).returncode
    ):
        pytest.skip("this machine gives an ordinary user no pid namespace")
    up = tmp_path / "up"
    node = tmp_path / "lib/openral_hal_node" / "hal"
    node.parent.mkdir(parents=True)
    node.write_text(_NODE)
    hal = [sys.executable, str(node), str(up)]
    hal += ["--ros-args", "__node:=openral_hal_testarm"] if with_hal else []
    new = _AS_USER
    (tmp_path / "ros2").write_text(_BY_HAND.format(hal=hal, up=str(up), new=new))
    launch = _LAUNCHES.format(robot="testarm").split()[1:]
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENRAL_")}
    done = subprocess.run(
        [*container, "setsid", sys.executable, str(tmp_path / "ros2"), *launch],
        env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=100, check=False,
    )  # fmt: skip
    assert "Nothing was stopped" in done.stderr, done.stderr[-2000:]
    commands = [c.removeprefix("kill -INT ") for c in _typed(done.stderr) if "-INT" in c]
    assert len(commands) == with_hal and not {"-1", "-0", "1", "0"} & set(
        " ".join(commands).split()
    )
    assert "or the container it runs in" in done.stderr or with_hal


def test_process_1_of_a_container_is_not_named_from_outside(tmp_path: Path) -> None:
    """A launch typed by hand: its number is another there. The HAL alone is named."""
    root = os.getuid() == 0  # else the container is this user's own, and is told from its graph
    container = ["unshare", *([] if root else ["--user", "--map-root-user"]),
                 "--pid", "--fork", "--mount-proc", "--kill-child"]  # fmt: skip
    if (
        shutil.which("unshare") is None
        or subprocess.run([*container, "true"], check=False).returncode
    ):
        pytest.skip("this machine gives this user no pid namespace")
    up = tmp_path / "up"
    node = tmp_path / "lib/openral_hal_node/hal"
    node.parent.mkdir(parents=True)
    node.write_text(_HIDDEN + _NODE)
    hal = [sys.executable, str(node), str(up), "--ros-args", "__node:=openral_hal_testarm"]
    (tmp_path / "ros2").write_text(f"{_HIDDEN}import subprocess; subprocess.run({hal!r})")
    launch = [
        sys.executable,
        str(tmp_path / "ros2"),
        *_LAUNCHES.format(robot="testarm").split()[1:],
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENRAL_", "OTEL_"))}
    outside = subprocess.Popen([*container, *launch], env=env, start_new_session=True)
    try:
        _until(up)
        said = _start_as_user().stderr
        assert "openral_hal_testarm" in said
        commands = re.findall(r"kill -INT ([-\d ]*\d)", said)
        assert len(commands) == root
        for command in commands:
            args = Path(f"/proc/{int(command)}/cmdline").read_bytes()
            assert b"openral_hal_node/hal" in args
    finally:
        outside.kill()
        outside.wait()


#: Two HALs in one process group, as a script starts them.
_TWO = """
import subprocess, sys, time
for args in {commands!r}: subprocess.Popen(args)
time.sleep(60)
"""


@pytest.mark.parametrize("other", ["otherarm", "testarm", ""])
def test_a_script_with_the_tag_and_two_robots_is_not_ended_whole(
    tmp_path: Path, other: str
) -> None:
    """The tag was inherited from its shell. A command for the group ended the other robot too."""
    from openral_core.exceptions import ROSConfigError

    node = tmp_path / "lib/openral_hal_node/hal"
    node.parent.mkdir(parents=True)
    node.write_text(_NODE)
    named = [["--ros-args", f"__node:=openral_hal_{r}"] if r else [] for r in ("testarm", other)]
    serials = ["env", "-u", "OTEL_RESOURCE_ATTRIBUTES"]
    commands = [
        [*serials, f"OPENRAL_UNIT_SERIAL=SN-{i + 1}", sys.executable, str(node),
         str(tmp_path / f"up{i}"), *args]
        for i, args in enumerate(named)
    ]  # fmt: skip
    script = subprocess.Popen(
        [sys.executable, "-c", _TWO.format(commands=commands)],
        env={**os.environ, **_env(tmp_path)}, start_new_session=True,
    )  # fmt: skip
    try:
        for i in range(2):
            _until(tmp_path / f"up{i}")
        with pytest.raises(ROSConfigError) as refused:
            _start()
        (command,) = re.findall(r"kill -INT ([-\d ]*\d)", str(refused.value))
        env = Path(f"/proc/{int(command)}/environ").read_bytes()
        assert b"OPENRAL_UNIT_SERIAL=SN-1" in env.split(b"\0")
    finally:
        os.killpg(script.pid, signal.SIGKILL)
        script.wait()


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize(
    ("args", "named"),
    [
        (
            "runner /lib/openral_hal_node/lifecycle_node.py --ros-args __node:=openral_hal_testarm",
            1,
        ),
        ("runner deploy_e2e.launch.py hal_node_name:=openral_hal_testarm hal_mode:=real", 1),
        ("runner /lib/openral_hal_node/lifecycle_node.py", 0),
        ("openral_hal_node.lifecycle_node", 0),
        ("openral_safety_watchdog.deadman_watchdog_node", 0),
    ],
)
def test_what_runs_as_a_python_module_is_found_too(
    args: str, named: int, tagged: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A HAL under ``python3 -m debugpy`` was refused, and then started beside without a word."""
    from openral_core.exceptions import ROSConfigError

    module, *rest = args.split()
    path = tmp_path / (module.replace(".", "/") + ".py")
    path.parent.mkdir(exist_ok=True)
    path.write_text(_NODE.replace("sys.argv[1]", repr(str(tmp_path / "up"))))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENRAL_", "OTEL_"))}
    env |= {"PYTHONPATH": str(tmp_path)} | (_env(tmp_path) if tagged else {})
    hal = subprocess.Popen(
        [sys.executable, "-X", "dev", "-um", module, *rest], env=env, start_new_session=True
    )
    try:
        _until(tmp_path / "up")
        if tagged or named:
            with pytest.raises(ROSConfigError, match=f"process group {hal.pid} ") as refused:
                _start()
            # No deploy starts a module, so its group is not known to be the graph's alone.
            assert (
                re.findall(r"kill -INT ([-\d ]*\d)", str(refused.value)) == [str(hal.pid)] * named
            )
        else:
            _start()
            out = " ".join(capsys.readouterr().out.split())
            assert f"pid {hal.pid} (python -m {module})" in out and "stop now" in out
    finally:
        hal.kill()
        hal.wait()


def test_words_in_a_command_line_are_no_graph(
    graph: Callable[..., subprocess.Popen[bytes]], capsys: pytest.CaptureFixture[str]
) -> None:
    """A shell whose script only named the watchdog kept a robot from starting."""
    words = "/lib/openral_safety_watchdog/deadman_watchdog_node.py __node:=openral_hal_testarm"
    running = [
        subprocess.Popen(["sh", "-c", f"sleep 60; : {words}"], start_new_session=True),
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *words.split()]),
        graph(f"/usr/bin/vim {words}"),
    ]
    try:
        time.sleep(0.3)
        _start()
        out = capsys.readouterr().out
        assert not [p.pid for p in running if str(p.pid) in out]
    finally:
        for p in running[:2]:
            p.kill()
            p.wait()
        subprocess.run(["pkill", "-g", str(running[0].pid)], check=False)


@pytest.mark.parametrize("name", ["", " --ros-args -r __node:=my_arm"])
def test_a_hal_started_by_hand_that_names_no_robot_is_printed(
    name: str,
    graph: Callable[..., subprocess.Popen[bytes]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    hal = graph(f"/lib/openral_hal_node/lifecycle_node.py{name}", OPENRAL_DEPLOY_GRAPH_ROOT="")
    _start()
    out = " ".join(capsys.readouterr().out.split())
    assert f"pid {hal.pid} (lifecycle_node.py)" in out and "stop now" in out


@pytest.mark.parametrize(
    ("args", "env", "said"),
    [
        (_HAL.format(robot="otherarm"), {"OTEL_RESOURCE_ATTRIBUTES": _nodes("SN-2")}, True),
        (_HAL.format(robot="otherarm"), {}, True),
        (_KERNEL, {"OPENRAL_DEPLOY_ROBOT": "real:otherarm"}, True),
        # Two arms of one model, each with its serial.
        (_HAL.format(robot="testarm"), {"OTEL_RESOURCE_ATTRIBUTES": _nodes("SN-2")}, True),
        # Simulations of the same robot: they reach no motor.
        (_HAL.format(robot="testarm"), {"OTEL_RESOURCE_ATTRIBUTES": _nodes("SN-1", "sim")}, False),
        (_LAUNCHES.format(robot="testarm") + " hal_mode:=sim", {}, False),
        (_KERNEL, {"OPENRAL_DEPLOY_ROBOT": "sim:testarm"}, False),
        # Not a deploy's at all.
        ("/lib/nav2_controller/controller_server", {"OPENRAL_DEPLOY_GRAPH_ROOT": ""}, False),
    ],
)
def test_another_robot_or_a_simulation_may_run_beside_it(
    args: str, env: dict[str, str], said: bool, graph: Callable[..., subprocess.Popen[bytes]],
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    other = graph(args, **env)
    _start()
    out = capsys.readouterr().out
    assert (
        f"another robot's graph runs on this computer: process group {other.pid}" in out
    ) == said
    assert other.poll() is None


def test_what_one_process_of_a_graph_says_counts_for_its_group(
    tmp_path: Path, graph: Callable[..., subprocess.Popen[bytes]]
) -> None:
    """Of a two-process graph the one names the robot and the other the serial."""
    from openral_cli.deploy_sim import _running_graphs

    up = tmp_path / "child"
    kernel = tmp_path / "openral_safety_kernel/safety_kernel_node"
    kernel.parent.mkdir()
    kernel.write_text(_NODE)
    shell = f"""
import os, subprocess, sys, time
env = {{**os.environ, "OTEL_RESOURCE_ATTRIBUTES": {_nodes("SN-2")!r}}}
subprocess.Popen([sys.executable, {str(kernel)!r}, {str(up)!r}], env=env)
time.sleep(60)
"""
    (tmp_path / "ros2").write_text(shell)
    launch = subprocess.Popen(
        [sys.executable, str(tmp_path / "ros2"), *_LAUNCHES.format(robot="testarm").split()[1:]],
        env={**os.environ, **_env(tmp_path), "OPENRAL_UNIT_SERIAL": ""}, start_new_session=True,
    )  # fmt: skip
    try:
        _until(up)
        (found,) = [g for g in _running_graphs()[0] if g.processes[0].pgid == launch.pid]
        assert (found.robot, found.serial, len(found.processes)) == (
            "openral_hal_testarm",
            "SN-2",
            2,
        )
        _start()  # another serial: another arm
    finally:
        os.killpg(launch.pid, signal.SIGKILL)
        launch.wait()


def test_deploy_run_checks_it_whatever_else_is_skipped(
    graph: Callable[..., subprocess.Popen[bytes]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import typer
    from openral_cli.deploy_sim import _hold_robot, resolve_launch_invocation, run_launch_invocation

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    serial = f"SN-{os.getpid()}"
    monkeypatch.setenv("OPENRAL_UNIT_SERIAL", serial)
    invocation = resolve_launch_invocation(
        config=None, robot_override="so100_follower", dashboard_port=4318,
        reset_to_pose_service=None, hal_mode="real",
        hal_param_overrides={"port": "/dev/ttyUSB0"},
    )  # fmt: skip
    left = graph(_HAL.format(robot="so100_follower"), ROS_DOMAIN_ID="[/x]")  # no markup
    with pytest.raises(typer.Exit):
        run_launch_invocation(invocation, run_preflight=False)
    out = " ".join(capsys.readouterr().out.split())
    assert "ROS_DOMAIN_ID=[/x]" in out
    assert "refusing to launch: a graph of this robot" in out
    assert f"kill -INT {left.pid} " in out and f"kill -9 -- -{left.pid} " in out
    again = _hold_robot("so100_follower", serial)  # the refused start keeps nothing
    assert again is not None
    again.close()


def test_what_another_process_says_of_itself_is_printed_as_text(
    graph: Callable[..., subprocess.Popen[bytes]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``[/x]`` in it ended ``deploy run`` with rich's MarkupError; an escape code is worse."""
    odd = "[/x]\x1b[2J"
    other = graph(_HAL.format(robot="otherarm"), OTEL_RESOURCE_ATTRIBUTES=_nodes(odd))
    _start()
    out = capsys.readouterr().out
    assert f"process group {other.pid}" in out and "[/x]?[2J" in out and "\x1b[2J" not in out


# --- two starts of one robot, on two domains ---

_CLAIM = """
import sys
from openral_cli import deploy_sim as d
from openral_core.exceptions import ROSConfigError
try: h = d._hold_robot(sys.argv[1], sys.argv[2] or None)
except ROSConfigError as e: print(e); raise SystemExit(7)
print("held", flush=True); sys.stdin.readline()
"""


@pytest.mark.parametrize(
    ("first", "second", "free"),
    [
        ("SN-1", "SN-1", False),
        ("SN-1", "", False),  # no serial: it may be that one
        ("", "SN-1", False),
        ("", "", False),
        ("SN-1", "SN-2", True),
    ],
)
def test_one_robot_is_held_by_one_deploy_on_any_domain(first: str, second: str, free: bool) -> None:
    """Two started at once on two domains: neither saw a graph yet, and both drove the robot."""
    from openral_cli import deploy_sim
    from openral_core.exceptions import ROSConfigError

    robot = f"testarm{os.getpid()}"
    other = subprocess.Popen(
        [sys.executable, "-c", _CLAIM, robot, first], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    assert other.stdin is not None and other.stdout is not None
    try:
        assert other.stdout.readline() == b"held\n"
        beside = deploy_sim._hold_robot(robot + "x", second or None)  # another model
        assert beside is not None
        beside.close()
        if free:
            hold = deploy_sim._hold_robot(robot, second or None)
        else:
            with pytest.raises(ROSConfigError, match="another `openral deploy`") as refused:
                deploy_sim._hold_robot(robot, second or None)
            assert "support the arm" in str(refused.value)
            other.kill()  # a crash lets go of it too
            other.wait()
            hold = deploy_sim._hold_robot(robot, second or None)
        assert hold is not None
        hold.close()
    finally:
        other.kill()
        other.wait()
        other.stdin.close()
        other.stdout.close()


def test_deploy_run_holds_its_robot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import typer
    from openral_cli import deploy_sim

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("OPENRAL_UNIT_SERIAL", f"SN-{os.getpid()}")
    monkeypatch.setenv("ROS_DOMAIN_ID", _DOMAIN)
    invocation = deploy_sim.resolve_launch_invocation(
        config=None, robot_override="so100_follower", dashboard_port=4318,
        reset_to_pose_service=None, hal_mode="real",
        hal_param_overrides={"port": "/dev/ttyUSB0"},
    )  # fmt: skip
    hold = deploy_sim._hold_robot("so100_follower", f"SN-{os.getpid()}")
    assert hold is not None
    with hold, pytest.raises(typer.Exit):
        deploy_sim.run_launch_invocation(invocation, run_preflight=False)
    out = " ".join(capsys.readouterr().out.split())
    assert "refusing to launch: another `openral deploy` starts or runs this robot" in out


def test_a_socket_that_cannot_be_made_is_not_called_another_deploy() -> None:
    """Any failure to bind was told as "another `openral deploy`", and a person looked for it."""
    # A refusal of the system's, as a container's security profile gives it.
    code = """
import sys
from openral_cli import deploy_sim as d
from openral_core.exceptions import ROSConfigError
def refuse(event, args):
    if event == "socket.bind": raise PermissionError(13, "Permission denied")
sys.addaudithook(refuse)
for ask in (lambda: d._hold_ros_domain({"ROS_DOMAIN_ID": "94"}), lambda: d._hold_robot("a", None)):
    try: ask()
    except ROSConfigError as e: print(e)
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.count("Permission denied") == 2 and "another `openral deploy`" not in out


# --- which graphs count, and as whose ---


def test_a_vendors_driver_started_by_hand_is_not_passed_over(
    graph: Callable[..., subprocess.Popen[bytes]], capsys: pytest.CaptureFixture[str]
) -> None:
    """``ros2_control_node`` drives an arm too: nothing was said, and the robot started."""
    node = graph("/lib/controller_manager/ros2_control_node", OPENRAL_DEPLOY_GRAPH_ROOT="")
    _start()
    out = " ".join(capsys.readouterr().out.split())
    assert f"pid {node.pid} (ros2_control_node)" in out and "stop now" in out


@pytest.mark.parametrize("real", ["hal", "kernel"])
def test_a_simulation_in_the_same_group_does_not_hide_a_real_robots_graph(
    tmp_path: Path, real: str
) -> None:
    """One script started both: the whole group counted as simulated, and the arm got a second
    driver."""
    from openral_core.exceptions import ROSConfigError

    names = {"hal": "openral_hal_node/hal", "kernel": "openral_safety_kernel/safety_kernel_node"}
    commands = []
    for i, (name, mode) in enumerate((("hal", "sim"), (real, "real"))):
        node = tmp_path / str(i) / "lib" / names[name]
        node.parent.mkdir(parents=True)
        node.write_text(_NODE)
        commands.append(
            ["env", "-u", "OTEL_RESOURCE_ATTRIBUTES", f"OPENRAL_DEPLOY_ROBOT={mode}:testarm",
             "OPENRAL_UNIT_SERIAL=SN-1", sys.executable, str(node), str(tmp_path / f"up{i}")]
        )  # fmt: skip
    script = subprocess.Popen(
        [sys.executable, "-c", _TWO.format(commands=commands)],
        env={**os.environ, **_env(tmp_path)}, start_new_session=True,
    )  # fmt: skip
    try:
        for i in range(2):
            _until(tmp_path / f"up{i}")
        with pytest.raises(ROSConfigError, match="Nothing was stopped") as refused:
            _start()
        said = str(refused.value)
        (pid,) = re.findall(r"args -p (\d+)`", said)  # one process; no command for the group
        env = Path(f"/proc/{pid}/environ").read_bytes()
        assert b"OPENRAL_DEPLOY_ROBOT=real:testarm" in env.split(b"\0") and "kill" not in said
    finally:
        os.killpg(script.pid, signal.SIGKILL)
        script.wait()


@pytest.mark.parametrize("launched", [False, True])
def test_another_users_driver_beside_a_simulation_is_taken_for_real(
    tmp_path: Path, launched: bool
) -> None:
    """Its environment cannot be read. It counted as simulated, and nothing was said of it."""
    hidden = tmp_path / "0/lib/openral_hal_node/hal"
    simulated = tmp_path / "1/lib/openral_hal_node/hal"
    for node, source in ((hidden, _HIDDEN + _NODE), (simulated, _NODE)):
        node.parent.mkdir(parents=True)
        node.write_text(source)
    ros = ["--ros-args", "-r", "__node:=openral_hal_testarm"]
    commands = [[sys.executable, str(hidden), str(tmp_path / "up0"), *ros]]
    if launched:  # by a simulation's launch
        launch = tmp_path / "bin/ros2"
        launch.parent.mkdir()
        launch.write_text(_TWO.format(commands=commands))
        commands = [[sys.executable, str(launch), "launch", "openral_rskill_ros",
                     "deploy_e2e.launch.py", "hal_mode:=sim"]]  # fmt: skip
    commands.append(
        ["env", "OPENRAL_DEPLOY_ROBOT=sim:testarm", sys.executable, str(simulated),
         str(tmp_path / "up1"), *ros]
    )  # fmt: skip
    kept = {k: v for k, v in os.environ.items() if not k.startswith(("OPENRAL_", "OTEL_"))}
    argv = [sys.executable, "-c", _TWO.format(commands=commands)]
    if os.getuid() == 0:  # else ``_start_as_user`` can read nothing of them, for its few rights
        argv = ["setpriv", "--bounding-set=-all", *argv]
        if shutil.which("setpriv") is None:
            pytest.skip("no setpriv to give root's rights up with")
    script = subprocess.Popen(argv, env=kept, start_new_session=True)
    try:
        for i in range(2):
            _until(tmp_path / f"up{i}")
        started = _start_as_user()
        said = started.stdout + started.stderr
        assert (f"process group {script.pid} " in said) is not launched, said
    finally:
        os.killpg(script.pid, signal.SIGKILL)
        script.wait()


def test_the_advice_shows_a_driver_that_goes_on_after_its_main_thread(
    graph: Callable[..., subprocess.Popen[bytes]],
) -> None:
    """``ps`` without ``-L`` calls it <defunct>, and the next command ends the safety kernel."""
    from openral_cli.deploy_sim import _end_by_hand

    node = graph(
        "/lib/openral_hal_node/hal",
        source="import ctypes, threading, time\n"
        "threading.Thread(target=time.sleep, args=(60,)).start()\n"
        "import sys; open(sys.argv[1], 'w').write('up')\n"
        "ctypes.CDLL(None).pthread_exit(None)\n",
    )
    time.sleep(0.5)
    (check,) = re.findall(r"`(ps [^`]+)`", _end_by_hand([], [node.pid], "kill -9 1"))
    lines = subprocess.run(check.split(), capture_output=True, text=True, check=False).stdout
    states = lines.splitlines()[1:]
    assert any("<defunct>" in line for line in states)
    assert any("<defunct>" not in line for line in states)


#: In a process list of its own: a robot's kernel left behind, as a group whose number begins with
#: 1, and a program that has nothing to do with it.
_TYPED_WITH_SUDO = """
import os, pathlib, shutil, subprocess, sys, time
sys.path[:0] = {path!r}
from openral_cli.deploy_sim import _refuse_second_graph_of_robot
from tests.unit.test_deploy_live_graph import _typed
while True:  # until the number of the next process begins with 1; threads use some up
    if (child := os.fork()) == 0: os._exit(0)
    os.waitpid(child, 0)
    if child >= 9 and str(child + 1).startswith("1"): break
kernel = subprocess.Popen([sys.executable, {node!r}], start_new_session=True,
    env={{**os.environ, "OPENRAL_DEPLOY_GRAPH_ROOT": "/x", "OPENRAL_DEPLOY_ROBOT": "real:testarm",
          "OPENRAL_UNIT_SERIAL": "SN-1"}})
bystander = subprocess.Popen(["sleep", "60"], start_new_session=True)
time.sleep(1.0)
assert str(kernel.pid).startswith("1"), kernel.pid
try:
    _refuse_second_graph_of_robot("testarm", "SN-1")
except Exception as exc:
    said = str(exc)
commands = _typed(said)
for command in commands:
    # Not the shell's own: ``sudo kill`` runs the program.
    subprocess.run([shutil.which("kill"), *command.split()[1:]], check=False)
time.sleep(0.5)
print("COMMANDS", len(commands), "KERNEL", kernel.poll(), "BYSTANDER", bystander.poll(), flush=True)
"""


def test_the_advised_command_ends_this_graph_alone_also_with_sudo(tmp_path: Path) -> None:
    """procps' ``kill -INT -12345`` reads ``-1``: it signalled every process on the computer."""
    alone = ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--mount-proc",
             "--kill-child"]  # fmt: skip
    if (
        shutil.which("unshare") is None
        or shutil.which("kill") is None
        or subprocess.run([*alone, "true"], check=False).returncode
    ):
        pytest.skip("this machine gives an ordinary user no process list of its own")
    node = tmp_path / "lib/openral_safety_kernel/safety_kernel_node"
    node.parent.mkdir(parents=True)
    node.write_text("import time; time.sleep(60)")
    path = [str(Path(__file__).parents[2]), *sys.path]
    # The guard, first: were the list of processes not its own, nothing may be signalled.
    guard = "import os; assert os.getppid() == 0\n"
    code = guard + _TYPED_WITH_SUDO.format(path=path, node=str(node))
    done = subprocess.run(
        [*alone, sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert "COMMANDS 1 KERNEL -9 BYSTANDER None" in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize("robot", ["testarm", "otherarm"])
def test_a_vendors_driver_in_another_graphs_group_is_said_too(
    graph: Callable[..., subprocess.Popen[bytes]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    robot: str,
) -> None:
    """One script started both. The driver alone was printed, beside another robot it was not."""
    from openral_cli.deploy_sim import _running_graphs

    hal, vendor = tmp_path / "lib/openral_hal_node/hal", tmp_path / "ros2_control_node"
    hal.parent.mkdir(parents=True)
    hal.write_text(_NODE)
    vendor.write_text(_NODE)
    commands = [
        [sys.executable, str(hal), str(tmp_path / "up0"), "--ros-args",
         f"__node:=openral_hal_{robot}"],
        [sys.executable, str(vendor), str(tmp_path / "up1")],
    ]  # fmt: skip
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENRAL_", "OTEL_"))}
    script = subprocess.Popen(
        [sys.executable, "-c", _TWO.format(commands=commands)], env=env, start_new_session=True
    )
    try:
        for i in range(2):
            _until(tmp_path / f"up{i}")
        _graphs, unsure = _running_graphs()
        assert [p.name for p in unsure if p.pgid == script.pid] == ["ros2_control_node"]
        if robot == "otherarm":
            _start()
            assert "(ros2_control_node)" in " ".join(capsys.readouterr().out.split())
    finally:
        os.killpg(script.pid, signal.SIGKILL)
        script.wait()


def test_two_robots_of_one_enrolment_run_side_by_side(
    graph: Callable[..., subprocess.Popen[bytes]], capsys: pytest.CaptureFixture[str]
) -> None:
    """``openral robot link`` gives every robot of a computer one serial."""
    graph(_HAL.format(robot="otherarm"), OTEL_RESOURCE_ATTRIBUTES=_nodes("SN-1"))
    _start()
    assert "If both are one machine, stop now" in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize(
    ("argv", "deploy"),
    [
        ("python3 /venv/bin/openral deploy run", True),
        ("python3 /venv/bin/openral", True),
        ("python3 -m openral_cli.main deploy run", True),
        ("python3 /ws/openral_cli/main.py deploy sim", True),
        ("python3 -m pdb /venv/bin/openral deploy run", True),
        ("python3 -m scalene /venv/bin/openral deploy run", True),
        ("python3-dbg /venv/bin/openral deploy run", True),
        ("", False),
        ("python3 -m debugpy --listen 5678 -m openral_cli.main deploy run", True),
        ("python3 /venv/bin/openral dashboard", False),
        ("code /home/u/openral", False),
        ("vim openral", False),
        ("sh /home/u/openral deploy", False),
        ("python3 supervisor.py /ws/openral", False),
    ],
)
def test_an_editor_on_a_folder_named_openral_is_no_deploy(argv: str, deploy: bool) -> None:
    from openral_cli.deploy_sim import _runs_deploy

    assert _runs_deploy(argv.split()) is deploy


def test_a_prompt_under_an_unknown_wrapper_is_one(tmp_path: Path) -> None:
    from openral_cli.deploy_sim import _runs_deploy

    program = tmp_path / "openral"
    program.write_text("#!/usr/bin/env python3\n")
    program.chmod(0o755)
    assert _runs_deploy(["python3", "-m", "scalene", str(program)])
    # One that cannot be looked at counts, as in another user's closed folder (root may look
    # everywhere, so here a name that no file system takes).
    assert _runs_deploy(["python3", "supervisor.py", f"/{'x' * 300}/openral"])


def test_a_socket_with_an_odd_name_does_not_stop_a_start() -> None:
    """``/proc/net/unix`` is bytes: any program's socket that is no UTF-8 ended every start."""
    from openral_cli.deploy_sim import _hold_robot

    with socket.socket(socket.AF_UNIX) as odd:
        odd.bind(b"\0odd-\xff\xfe" + str(os.getpid()).encode())
        hold = _hold_robot("testarm", f"SN-{os.getpid()}")
        assert hold is not None
        hold.close()


def test_a_kernel_under_a_debugger_is_known_and_gets_no_sigint() -> None:
    """The advised command sent it one, and the next start after a crash would be free."""
    from openral_cli.deploy_sim import _graph_process

    kernel = "/ws/lib/openral_safety_kernel/safety_kernel_node"
    held = subprocess.Popen(
        ["pdb", "-c", "import time; print(flush=True); time.sleep(60)", kernel],
        executable="/usr/bin/python3", stdout=subprocess.PIPE,
    )  # fmt: skip
    plain = subprocess.Popen(["sleep", "60"])
    try:
        assert held.stdout is not None and held.stdout.readline()
        found = _graph_process(held.pid)
        assert found is not None and found.stops
        assert _graph_process(plain.pid) is None
    finally:
        for process in (held, plain):
            process.kill()
            process.wait()
