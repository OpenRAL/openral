"""The orphan sweep only ever reaps this CLI's own graph: same domain, same checkout (#418).

On Spark (2026-10-17) two sessions ran deploy sims from different worktrees on the same
host. The argv sweep (``_kill_orphan_openral_graph_processes``) matched every deploy graph
of the user, so one session's deploy start or exit could SIGKILL the other's live graph.
It now requires the process's own environment to carry this graph's ``ROS_DOMAIN_ID`` and
checkout (``OPENRAL_DEPLOY_GRAPH_ROOT``, set on every launch env). Real processes: three
fake graph members differing only in domain and checkout.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from openral_core.exceptions import ROSConfigError
from rich.console import Console

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the sweep reads /proc")

#: This run's own: the sweep rightly waits for an untagged driver on its domain, also for one of
#: another test run on the same computer. No ROS runs here, so any text will do.
_DOMAIN, _OTHER_DOMAIN = f"{os.getpid()}-a", f"{os.getpid()}-b"


def _fake_member(domain: str, root: str) -> subprocess.Popen[bytes]:
    env = {**os.environ, "ROS_DOMAIN_ID": domain, "OPENRAL_DEPLOY_GRAPH_ROOT": root}
    # The needle sits in argv, as a real `ros2 launch ... deploy_e2e.launch.py` has it.
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "deploy_e2e.launch.py"], env=env
    )


def test_the_sweep_spares_other_domains_and_other_checkouts(tmp_path: Path) -> None:
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    mine_root, other_root = str(tmp_path / "wt-a"), str(tmp_path / "wt-b")
    mine = _fake_member(_DOMAIN, mine_root)
    other_domain = _fake_member(_OTHER_DOMAIN, mine_root)
    other_checkout = _fake_member(_DOMAIN, other_root)
    members = (mine, other_domain, other_checkout)
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not all(
            b"deploy_e2e" in Path(f"/proc/{p.pid}/cmdline").read_bytes() for p in members
        ):
            time.sleep(0.01)
        env = {"ROS_DOMAIN_ID": _DOMAIN, "OPENRAL_DEPLOY_GRAPH_ROOT": mine_root}
        assert _kill_orphan_openral_graph_processes(env) == 1
        assert mine.wait(timeout=5) == -9
        for p in (other_domain, other_checkout):
            with pytest.raises(subprocess.TimeoutExpired):
                p.wait(timeout=0.5)
    finally:
        for p in members:
            p.kill()
            p.wait()


_ROOT = "OPENRAL_DEPLOY_GRAPH_ROOT"
_HAL = "/ws/install/lib/openral_hal_node/lifecycle_node.py"
_DEADMAN = "/ws/install/lib/openral_safety_watchdog/deadman_watchdog_node.py"
_KERNEL = "/ws/install/lib/openral_safety_kernel/safety_kernel_node"
_SLEEP = shutil.which("sleep") or "/bin/sleep"


def _members(
    tmp_path: Path, *exes: str, tagged: bool = True, robot: str = "", user: int | None = None
) -> list[subprocess.Popen[bytes]]:
    """Real processes with the command lines that ROS gives such programs."""
    env = {**os.environ, "ROS_DOMAIN_ID": _DOMAIN, "OPENRAL_DEPLOY_ROBOT": robot}
    env.pop(_ROOT, None)
    if tagged:
        env[_ROOT] = str(tmp_path)
    found = []
    for exe in exes:
        path = Path(f"{tmp_path}{exe}")
        if path.suffix == ".py":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("import time; time.sleep(60)")
            found.append(subprocess.Popen([sys.executable, str(path), "--ros-args"], env=env))
        else:
            found.append(subprocess.Popen([str(path), "60"], executable=_SLEEP, env=env, user=user))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not all(
        e.encode() in Path(f"/proc/{p.pid}/cmdline").read_bytes()
        for p, e in zip(found, exes, strict=True)
    ):
        time.sleep(0.01)
    return found


@pytest.mark.parametrize(
    "hal_exe",
    [
        "/ws/install/lib/openral_hal_node/lifecycle_node.py",
        "/ws/install-robot/lib/openral_hal_node/lifecycle_node.py",
        "/ws/install/openral_hal_node/lib/openral_hal_node/lifecycle_node.py",
        "/ws/packages/openral_hal_node/openral_hal_node/lifecycle_node.py",
    ],
    ids=["merged", "another folder", "a folder for each package", "from the sources"],
)
def test_the_sweep_ends_the_stop_sources_after_the_robots_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hal_exe: str
) -> None:
    """Whoever could still move the robot is dead, not only killed, before the kernel goes."""
    from openral_cli import deploy_sim

    sources = [
        _KERNEL,
        _DEADMAN,
        "/ws/install/lib/openral_safety_watchdog/hardware_estop_node.py",
        "/ws/install/lib/openral_human_estop/forwarder_node.py",
    ]
    members = _members(tmp_path, *sources, hal_exe)  # the sources have the lower pids
    hal = members[-1]
    order: list[tuple[int, bool]] = []
    real_kill = os.kill

    def watch(pid: int, signum: int) -> None:
        order.append((pid, hal.poll() is None))
        real_kill(pid, signum)

    monkeypatch.setattr(os, "kill", watch)
    try:
        env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
        assert deploy_sim._kill_orphan_openral_graph_processes(env) == 5
        assert order[0] == (hal.pid, True)
        assert sorted(order[1:]) == sorted((p.pid, False) for p in members[:-1])
        assert [p.wait(timeout=5) for p in members] == [-9] * 5
    finally:
        for p in members:
            p.kill()
            p.wait()


@pytest.mark.parametrize(
    ("driver_exe", "by_hand"),
    [
        ("/ws/install/openral_hal_vendor/lib/openral_hal_vendor/driver", False),
        ("/opt/ros/jazzy/lib/controller_manager/ros2_control_node", False),
        ("/ws/install/lib/openral_hal_node/lifecycle_node.py", True),
    ],
)
def test_the_sweep_leaves_the_kernel_and_the_deadman_while_a_driver_is_still_there(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], driver_exe: str, by_hand: bool
) -> None:
    """One this sweep does not know, or may not end. The operator reads what it is, and that
    ending it can drop the robot."""
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    tmp_path /= "a_long_folder_name_" * 8  # the path is what the operator looks for
    members = [
        *_members(tmp_path, _KERNEL, _DEADMAN),
        *_members(tmp_path, driver_exe, tagged=not by_hand),
    ]
    kernel, deadman, driver = members
    env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    try:
        assert _kill_orphan_openral_graph_processes(env) == 0
        assert [p.poll() for p in members] == [None] * 3
        assert str(driver.pid) in capsys.readouterr().out
        with pytest.raises(ROSConfigError) as refused:  # no new deploy beside them
            _kill_orphan_openral_graph_processes(env, before_start=True)
        text = str(refused.value)
        assert f"pid {driver.pid}: " in text and driver_exe in text
        assert "Support the robot before you end one of them, it can fall" in text
        assert f"kill -9 {' '.join(map(str, sorted((kernel.pid, deadman.pid))))}\n" in text
        assert [p.poll() for p in members] == [None] * 3
        driver.kill()
        driver.wait()
        assert _kill_orphan_openral_graph_processes(env) == 2
        assert [kernel.wait(timeout=5), deadman.wait(timeout=5)] == [-9, -9]
    finally:
        for p in members:
            p.kill()
            p.wait()


def test_a_closed_terminal_does_not_end_the_clean_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ssh session is gone, and the kernel has to stay: the text has nowhere to go."""
    from openral_cli import deploy_sim

    members = [*_members(tmp_path, _KERNEL), *_members(tmp_path, _HAL, tagged=False)]
    master, slave = os.openpty()
    os.close(master)
    env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    try:
        with os.fdopen(slave, "w", buffering=1, closefd=True) as gone:
            with pytest.raises(OSError):
                os.write(slave, b"x")
            monkeypatch.setattr(deploy_sim, "_console", Console(file=gone))
            assert deploy_sim._kill_orphan_openral_graph_processes(env) == 0
            with contextlib.suppress(OSError):  # what the console could not write
                gone.close()
        assert [p.poll() for p in members] == [None] * 2
    finally:
        for p in members:
            p.kill()
            p.wait()


def test_a_program_that_only_names_a_drivers_file_does_not_hold_up_the_start(
    tmp_path: Path,
) -> None:
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    log = tmp_path / "packages/openral_hal_node/stdout.log"
    log.parent.mkdir(parents=True)
    log.touch()
    (kernel,) = _members(tmp_path, _KERNEL)
    env = {**os.environ, "ROS_DOMAIN_ID": _DOMAIN}
    env.pop(_ROOT, None)
    tail = subprocess.Popen(["tail", "-f", str(log)], env=env)
    try:
        sweep = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
        assert _kill_orphan_openral_graph_processes(sweep, before_start=True) == 1
        assert kernel.wait(timeout=5) == -9
        assert tail.poll() is None
    finally:
        for p in (kernel, tail):
            p.kill()
            p.wait()


@pytest.mark.parametrize(
    ("command", "driver"),
    [
        ("/usr/bin/python3 -u /ws/lib/openral_hal_node/lifecycle_node.py --ros-args", True),
        ("python3 -m openral_hal_node.lifecycle_node", True),
        ("python3 --check-hash-based-pycs always -m openral_hal_node.lifecycle_node", True),
        ("/opt/ros/jazzy/lib/controller_manager/ros2_control_node --ros-args", True),
        ("/opt/ros/jazzy/lib/ur_robot_driver/ur_ros2_control_node", True),
        ("./ros2_control_node", True),
        ("/ws/lib/openral_hal_vendor/driver", True),
        # ALOHA's arms need it before a deploy, so it is no stray driver.
        ("/opt/interbotix/lib/interbotix_xs_sdk/xs_sdk --ros-args", False),
        ("/ws/lib/openral_hal_vendor/openral_vendor_driver", True),
        ("python3 /ws/src/openral_hal_vendor/openral_vendor/driver.py", True),
        ("python3 -m debugpy --listen 5678 /ws/lib/openral_hal_node/lifecycle_node.py", True),
        ("/ws/src/openral_hal_vendor/scripts/driver.py", True),
        ("python3 /venv/bin/openral_hal_vendor", True),
        ("/ws/install/openral_hal_vendor/bin/driver", True),
        ("python3 /home/u/openral_hal_vendor/scripts/driver.py", True),
        ("python3 openral_hal_vendor/scripts/driver.py", True),
        ("/ws/openral_hal_vendor/install/vendor_driver/lib/vendor_driver/driver_node", True),
        ("/opt/openral_hal_vendor/venv/bin/vendor_driver", True),
        ("python3 /ws/src/openral_hal_vendor/python/openral_vendor/driver.py", True),
        ("python3 -m debugpy --connect 127.0.0.1:5 -m openral_hal_node.lifecycle_node", True),
        ("valgrind -s /opt/ros/jazzy/lib/controller_manager/ros2_control_node --ros-args", True),
        ("python3 -m debugpy --connect h:5 --parent-session-pid 42 /w/openral_hal_x/d.py", True),
        ("python3 -m cProfile --sort time /ws/lib/openral_hal_node/lifecycle_node.py", True),
        ("python3 -m pdb --command c /ws/lib/openral_hal_node/lifecycle_node.py", True),
        ("python3 -m cProfile -s time /ws/lib/openral_hal_node/lifecycle_node.py", True),
        ("valgrind python3 /ws/lib/openral_hal_node/lifecycle_node.py", True),
        ("python3 -m debugpy --connect h:5 -m pytest packages/openral_hal_node/t.py", False),
        ("valgrind /lib/safety_kernel_node --params-file /ws/openral_hal_rizon/c.yaml", False),
        ("python3 /u/openral_hal_fix/env/bin/openral deploy run", False),
        ("python3 /u/src/openral_hal_fix/.venv/bin/openral dashboard", False),
        # Ubuntu's /usr/bin/valgrind runs this one.
        ("/usr/bin/valgrind.bin /opt/ros/jazzy/lib/controller_manager/ros2_control_node", True),
        ("valgrind --tool=memcheck /opt/ros/jazzy/lib/controller_manager/ros2_control_node", True),
        ("/u/openral_hal_fix/install/lib/openral_safety_kernel/safety_kernel_node", False),
        ("/usr/bin/python3 /u/openral_hal_fix/lib/openral_human_estop/forwarder_node.py", False),
        ("python3 -m debugpy packages/openral_human_estop/forwarder_node.py", False),
        ("python -m pytest packages/openral_hal_node/test", False),
        ("vim packages/openral_hal_node/openral_hal_node/lifecycle_node.py", False),
        ("python3 -c pass /ws/lib/openral_hal_node/lifecycle_node.py", False),
        ("", False),
    ],
)
def test_a_driver_is_told_by_the_program_that_runs(command: str, driver: bool) -> None:
    from openral_cli.deploy_sim import _is_driver

    assert _is_driver(command.split(" ")) is driver


def test_a_driver_whose_main_thread_ended_still_counts(tmp_path: Path) -> None:
    """Linux shows no command line for it, but its other threads can still drive the robot."""
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    hal = tmp_path / "lib/openral_hal_node/lifecycle_node.py"
    hal.parent.mkdir(parents=True)
    hal.write_text(
        "import ctypes, os, threading, time\n"
        "threading.Thread(target=time.sleep, args=(60,)).start()\n"
        "print('started', flush=True)\n"
        # The system call `exit`: it ends this one thread, without unwinding its stack.
        "ctypes.CDLL(None).syscall({'x86_64': 60, 'aarch64': 93}[os.uname().machine], 0)\n"
    )
    env = {**os.environ, "ROS_DOMAIN_ID": _DOMAIN}
    env.pop(_ROOT, None)
    (kernel,) = _members(tmp_path, _KERNEL)
    driver = subprocess.Popen([sys.executable, str(hal)], env=env, stdout=subprocess.PIPE)
    sweep = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    try:
        assert driver.stdout is not None and driver.stdout.readline() == b"started\n"
        cmdline = Path(f"/proc/{driver.pid}/cmdline")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and cmdline.read_bytes():
            time.sleep(0.01)
        assert not cmdline.read_bytes(), Path(f"/proc/{driver.pid}/status").read_text()
        assert driver.poll() is None
        with pytest.raises(ROSConfigError, match=f"pid {driver.pid}: .*lifecycle_node.py"):
            _kill_orphan_openral_graph_processes(sweep, before_start=True)
        assert kernel.poll() is None
        driver.kill()
        driver.wait(timeout=5)
        assert _kill_orphan_openral_graph_processes(sweep, before_start=True) == 1
    finally:
        for p in (kernel, driver):
            p.kill()
            p.wait()


def test_the_sweep_spares_the_kernel_of_a_deploy_that_starts_meanwhile(tmp_path: Path) -> None:
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    (old,) = _members(tmp_path, _KERNEL)
    (driver,) = _members(tmp_path, _HAL, tagged=False)  # the sweep waits for it
    started: list[subprocess.Popen[bytes]] = []

    def next_deploy() -> None:
        time.sleep(0.3)
        started.extend(_members(tmp_path, _KERNEL))
        driver.kill()
        driver.wait()

    other = threading.Thread(target=next_deploy)
    other.start()
    try:
        assert _kill_orphan_openral_graph_processes(
            {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
        )
        other.join()
        assert old.wait(timeout=5) == -9
        assert [p.poll() for p in started] == [None]
    finally:
        other.join()
        for p in (old, driver, *started):
            p.kill()
            p.wait()


def test_a_program_that_just_started_is_not_taken_for_another_graphs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Linux shows its command line a moment before its environment."""
    from openral_cli import deploy_sim

    (kernel,) = _members(tmp_path, _KERNEL)
    environ = Path(f"/proc/{kernel.pid}/environ")
    looks: list[bytes] = []
    read = Path.read_bytes

    def early(path: Path) -> bytes:
        if path != environ:
            return read(path)
        looks.append(b"" if len(looks) < 3 else read(path))
        return looks[-1]

    monkeypatch.setattr(Path, "read_bytes", early)
    try:
        env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
        assert deploy_sim._kill_orphan_openral_graph_processes(env, before_start=True) == 1
        assert kernel.wait(timeout=5) == -9
    finally:
        kernel.kill()
        kernel.wait()


def test_a_process_that_shows_no_environment_is_of_an_unknown_graph() -> None:
    """Not of domain 0, untagged: the sweep waits for a driver whose graph it cannot tell.

    Not named like a driver here, or the sweep of another test run would wait for it."""
    from openral_cli.deploy_sim import _proc_identity

    bare = subprocess.Popen([_SLEEP, "60"], env={})
    try:
        assert _proc_identity(Path(f"/proc/{bare.pid}")) is None
    finally:
        bare.kill()
        bare.wait()


_VENDOR = "/opt/ros/jazzy/lib/controller_manager/ros2_control_node"
_RUNTIME = "/ws/install/lib/openral_rskill_ros/runtime_node"


def _spare(members: list[subprocess.Popen[bytes]]) -> None:
    for p in members:
        p.kill()
        p.wait()


@pytest.mark.parametrize("sources", [(_KERNEL, _DEADMAN), ()], ids=["whole graph", "hal alone"])
@pytest.mark.parametrize("tagged", [True, False], ids=["of the deploy", "by hand"])
def test_a_start_ends_nothing_beside_a_driver_that_stays(
    tmp_path: Path, sources: tuple[str, ...], tagged: bool
) -> None:
    """The HAL is what makes a ros2_control robot stop. It was ended first, and the driver that
    was found after that kept the arms powered, out of reach of the E-stop."""
    from openral_cli.deploy_sim import _stop_leftover_graph

    old = _members(tmp_path, _HAL, _RUNTIME, *sources)
    members = [*old, *_members(tmp_path, _VENDOR, tagged=tagged)]
    env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    try:
        with pytest.raises(ROSConfigError) as refused:
            _stop_leftover_graph(env, grace_s=0.5)
        text = str(refused.value)
        assert f"pid {members[-1].pid}: " in text and f"pid {old[0].pid}: " not in text
        # What commands the robot is ended, and nothing on which a stop may depend.
        assert old[1].wait(timeout=5) == -2
        assert f"policy of the old deploy (pid {old[1].pid}) was ended" in text
        assert "hold a pose under power" in text and "Then start the deploy again" in text
        assert "nothing else was stopped" in text and f"  kill -INT {old[0].pid}\n" in text
        # The E-stop is not praised when nothing is left that serves it.
        assert ("may still reach them" in text) is ("does not work" not in text) is bool(sources)
        rest = [p for p in members if p is not old[1]]
        assert [p.poll() for p in rest] == [None] * len(rest)
        members[-1].kill()
        members[-1].wait()
        assert _stop_leftover_graph(env, grace_s=5.0) == len(old) - 1
        assert all(p.wait(timeout=5) for p in old)
    finally:
        _spare(members)


def test_the_end_of_a_deploy_keeps_the_hal_beside_a_driver_that_stays(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    members = [
        *_members(tmp_path, _HAL, _KERNEL, _RUNTIME),
        *_members(tmp_path, _VENDOR, tagged=False),
    ]
    try:
        env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
        assert _kill_orphan_openral_graph_processes(env) == 1
        assert members[2].wait(timeout=5) == -9
        assert [members[k].poll() for k in (0, 1, 3)] == [None] * 3
        assert f"pid {members[3].pid}: " in capsys.readouterr().out
    finally:
        _spare(members)


@pytest.mark.parametrize("robot", ["real:arm", "sim:arm"])
def test_another_users_driver_counts_for_a_real_robot(tmp_path: Path, robot: str) -> None:
    """A driver runs as root, or as a service's user. It was passed over without a word."""
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    if os.getuid() != 0:
        pytest.skip("only root can start another user's process")
    members = [
        *_members(tmp_path, _KERNEL, robot=robot),
        *_members(tmp_path, _VENDOR, tagged=False, user=65534),
    ]
    kernel, driver = members
    env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    try:
        if robot == "sim:arm":
            assert _kill_orphan_openral_graph_processes(env, before_start=True) == 1
            return
        with pytest.raises(ROSConfigError, match=f"pid {driver.pid} of user "):
            _kill_orphan_openral_graph_processes(env, before_start=True)
        assert kernel.poll() is None
    finally:
        _spare(members)


@pytest.mark.parametrize("robot", ["real:arm", "", "sim:arm"])
@pytest.mark.parametrize("container", [True, False])
def test_a_real_robots_kernel_is_never_ended_without_a_word(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    robot: str,
    container: bool,
) -> None:
    """A driver on the host, seen from a container, or with an unknown name cannot be found."""
    from openral_cli import deploy_sim

    monkeypatch.setattr(deploy_sim, "_in_initial_pid_namespace", lambda: not container)
    (kernel,) = _members(tmp_path, _KERNEL, robot=robot)
    try:
        env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
        assert deploy_sim._kill_orphan_openral_graph_processes(env, before_start=True) == 1
        out = " ".join(capsys.readouterr().out.split())
        assert (f"(pid {kernel.pid}): no driver" in out) == (robot != "sim:arm")
        assert ("outside this container" in out) == (container and robot != "sim:arm")
    finally:
        _spare([kernel])


def test_a_closed_pipe_does_not_end_the_clean_up(tmp_path: Path) -> None:
    """``| tee`` and Ctrl+C: rich makes ``SystemExit`` of it, and the end was not recorded."""
    members = [*_members(tmp_path, _KERNEL), *_members(tmp_path, _HAL, tagged=False)]
    env = {**os.environ, "ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    code = """
import sys
from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes
sys.stdin.readline()  # until nobody reads the output
left = _kill_orphan_openral_graph_processes()
print("the clean-up went on:", left, file=sys.stderr)
"""
    clean_up = subprocess.Popen(
        [sys.executable, "-c", code],
        env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )  # fmt: skip
    try:
        assert clean_up.stdout is not None
        clean_up.stdout.close()
        clean_up.stdout = None
        _, said = clean_up.communicate(b"\n", timeout=60)
        assert b"the clean-up went on: 0" in said, said.decode()
        assert f"pid {members[1].pid}".encode() in said  # stderr is still read
        assert [p.poll() for p in members] == [None] * 2
    finally:
        _spare([*members, clean_up])


def test_a_driver_that_comes_during_the_clean_up_is_not_told_as_within_reach(
    tmp_path: Path,
) -> None:
    """The HAL has let go by then, and what hung is ended before the start is refused."""
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    members = [
        *_members(tmp_path, _KERNEL, _RUNTIME),
        *_members(tmp_path, _VENDOR, tagged=False),
    ]
    env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    try:
        with pytest.raises(ROSConfigError, match="may not reach them"):
            _kill_orphan_openral_graph_processes(env, before_start=True)
        assert members[1].wait(timeout=5) == -9
        assert [members[k].poll() for k in (0, 2)] == [None] * 2
    finally:
        _spare(members)


def test_nothing_is_kept_once_the_hal_has_ended_by_itself(tmp_path: Path) -> None:
    from openral_cli.deploy_sim import _stop_leftover_graph

    (hal,) = _members(tmp_path, _HAL)
    (vendor,) = _members(tmp_path, _VENDOR, tagged=False)
    ending = threading.Timer(0.5, hal.kill)
    ending.start()
    try:
        _stop_leftover_graph({"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}, grace_s=0.5)
        assert vendor.poll() is None
    finally:
        ending.cancel()
        _spare([hal, vendor])


def test_a_simulated_hal_alone_is_ended_beside_any_driver(tmp_path: Path) -> None:
    from openral_cli.deploy_sim import _stop_leftover_graph

    (hal,) = _members(tmp_path, _HAL, robot="sim:arm")
    (vendor,) = _members(tmp_path, _VENDOR, tagged=False)
    try:
        env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
        assert _stop_leftover_graph(env, grace_s=5.0) == 1
        assert vendor.poll() is None
    finally:
        _spare([hal, vendor])


@pytest.mark.parametrize("other", ["arm", "otherarm"])
def test_another_users_driver_of_another_robot_holds_up_nothing(tmp_path: Path, other: str) -> None:
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    if os.getuid() != 0:
        pytest.skip("only root can start another user's process")
    (kernel,) = _members(tmp_path, _KERNEL, robot="real:arm")
    (driver,) = _members(tmp_path, _VENDOR, tagged=False, robot=f"real:{other}", user=65534)
    env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    try:
        if other == "otherarm":
            assert _kill_orphan_openral_graph_processes(env, before_start=True) == 1
            return
        with pytest.raises(ROSConfigError, match=f"pid {driver.pid} of user "):
            _kill_orphan_openral_graph_processes(env, before_start=True)
        assert kernel.poll() is None
    finally:
        _spare([kernel, driver])


@pytest.mark.parametrize("stays", [True, False])
def test_the_exit_code_of_a_deploy_tells_that_a_part_stayed(tmp_path: Path, stays: bool) -> None:
    from openral_cli import deploy_sim

    members = _members(tmp_path, _KERNEL)
    if stays:
        members += _members(tmp_path, _VENDOR, tagged=False)
    env = {**os.environ, "ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    try:
        assert deploy_sim._run_launch(["true"], env, grace_s=1.0) == stays
        if stays:
            assert members[0].poll() is None
        else:
            assert members[0].wait(timeout=5) == -9
    finally:
        _spare(members)


def test_a_simulations_hal_is_ended_though_its_kernel_stays(tmp_path: Path) -> None:
    """It kept the GPU and the shared memory. A stop of a simulation needs no HAL."""
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    members = [
        *_members(tmp_path, _HAL, _KERNEL, robot="sim:arm"),
        *_members(tmp_path, _VENDOR, tagged=False),
    ]
    try:
        env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
        assert _kill_orphan_openral_graph_processes(env) == 1
        assert members[0].wait(timeout=5) == -9
        assert [p.poll() for p in members[1:]] == [None] * 2
    finally:
        _spare(members)


def test_the_robot_of_an_old_graph_is_known_after_its_hal_has_ended(tmp_path: Path) -> None:
    """Only the HAL of an older version says it. Another user's other robot held up the start."""
    from openral_cli.deploy_sim import _stop_leftover_graph

    if os.getuid() != 0:
        pytest.skip("only root can start another user's process")
    members = _members(tmp_path, _KERNEL)
    env = {**os.environ, "ROS_DOMAIN_ID": _DOMAIN}
    env.pop("OPENRAL_DEPLOY_ROBOT", None)
    env.pop(_ROOT, None)
    wait = "import time; print(flush=True); time.sleep(60)"
    for robot, tag, user in (("arm", {_ROOT: str(tmp_path)}, None), ("otherarm", {}, 65534)):
        members.append(
            subprocess.Popen(
                [_HAL, "-c", wait, "--ros-args", "-r", f"__node:=openral_hal_{robot}"],
                executable="/usr/bin/python3", env={**env, **tag}, user=user,
                stdout=subprocess.PIPE,
            )
        )  # fmt: skip
        assert members[-1].stdout is not None and members[-1].stdout.readline()
    try:
        env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
        assert _stop_leftover_graph(env, grace_s=5.0) == 2
        assert members[2].poll() is None
    finally:
        _spare(members)


@pytest.mark.parametrize(
    ("by", "launch", "stays"),
    [
        ("a launch", "hal_node_name:=openral_hal_otherarm hal_mode:=real", False),
        ("a launch", "hal_node_name:=openral_hal_arm hal_mode:=sim", False),
        ("a launch", "hal_node_name:=openral_hal_arm hal_mode:=real", True),
        # It may start the drivers of two robots.
        ("a script", "hal_node_name:=openral_hal_otherarm hal_mode:=real", True),
    ],
)
def test_another_users_launch_says_whose_its_driver_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str, launch: str, stays: bool
) -> None:
    """For who is not root, the driver itself says nothing: its environment is hidden."""
    from openral_cli import deploy_sim

    if os.getuid() != 0:
        pytest.skip("only root can start another user's process")
    members = _members(tmp_path, _KERNEL, robot="real:arm")
    env = {**os.environ, "ROS_DOMAIN_ID": _DOMAIN}
    env.pop(_ROOT, None)
    env.pop("OPENRAL_DEPLOY_ROBOT", None)
    code = """
import json, subprocess, sys, time
wait = "import time; print(flush=True); time.sleep(60)"
for name, *args in json.loads(sys.argv[1]):
    child = subprocess.Popen([name, "-c", wait, *args], executable="/usr/bin/python3",
                             stdout=subprocess.PIPE)
    child.stdout.readline()
    print(child.pid, flush=True)
time.sleep(60)
"""
    (kernel,) = members
    other = [_HAL, "--ros-args", "-r", "__node:=openral_hal_otherarm"]
    children = [[_VENDOR], *([other] if by == "a script" else [])]
    first = "/bin/script" if by == "a script" else "/opt/ros/jazzy/bin/ros2"
    started = subprocess.Popen(
        [first, "-c", code, json.dumps(children),
         "launch", "deploy_e2e.launch.py", *launch.split()],
        executable="/usr/bin/python3", env=env, user=65534, stdout=subprocess.PIPE,
        start_new_session=True,
    )  # fmt: skip
    assert started.stdout is not None
    pids = [int(started.stdout.readline()) for _ in children]
    driver = pids[0]
    # Root may read it, so the kernel's answer to another user is given here.
    theirs, read = {started.pid, *pids}, deploy_sim._read_environ
    monkeypatch.setattr(
        deploy_sim,
        "_read_environ",
        lambda entry: None if int(entry.name) in theirs else read(entry),
    )
    old = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    try:
        if stays:
            with pytest.raises(ROSConfigError, match=f"pid {driver} of user "):
                deploy_sim._kill_orphan_openral_graph_processes(old, before_start=True)
        else:
            assert deploy_sim._kill_orphan_openral_graph_processes(old, before_start=True) == 1
    finally:
        os.killpg(started.pid, 9)
        _spare([kernel, started])


def test_the_kernel_is_not_ended_silently_beside_the_driver_of_alohas_arms(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    members = [
        *_members(tmp_path, _KERNEL, robot="real:aloha_bimanual"),
        *_members(tmp_path, "/opt/interbotix/lib/interbotix_xs_sdk/xs_sdk", tagged=False),
    ]
    env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    try:
        assert _kill_orphan_openral_graph_processes(env, before_start=True) == 1
        said = " ".join(capsys.readouterr().out.split())
        assert f"pid {members[1].pid}" in said and "keep the arms powered" in said
        assert members[1].poll() is None
    finally:
        _spare(members)


def test_a_checkout_named_like_a_hal_package_is_none(tmp_path: Path) -> None:
    from openral_cli.deploy_sim import _is_driver

    program = tmp_path / "openral_hal_fix/install/lib/controller_manager/spawner"
    assert _is_driver([str(program)])  # as far as known, a vendor's
    core = tmp_path / "openral_hal_fix/python/core"
    core.mkdir(parents=True)
    assert _is_driver([str(program)])  # a vendor may have such a folder, too
    (core / "src/openral_core").mkdir(parents=True)
    assert not _is_driver([str(program)])


def test_a_process_that_has_just_ended_does_not_make_a_simulation_real(tmp_path: Path) -> None:
    from openral_cli.deploy_sim import _may_be_real

    sim, ended = _members(tmp_path, _KERNEL, _RUNTIME, robot="sim:arm")
    (real,) = _members(tmp_path, _KERNEL, robot="real:arm")
    try:
        ended.kill()
        time.sleep(0.2)  # not waited for yet
        assert not _may_be_real([sim.pid, ended.pid])
        ended.wait()
        assert not _may_be_real([sim.pid, ended.pid])
        assert _may_be_real([sim.pid, real.pid])
    finally:
        _spare([sim, ended, real])


def test_without_the_old_hal_no_e_stop_is_promised(tmp_path: Path) -> None:
    """The kernel is there, but on a ros2_control robot only the HAL makes a stop of its stop."""
    from openral_cli.deploy_sim import _stop_leftover_graph

    members = [*_members(tmp_path, _KERNEL), *_members(tmp_path, _VENDOR, tagged=False)]
    try:
        with pytest.raises(ROSConfigError, match="may not reach them: nothing was stopped"):
            _stop_leftover_graph({"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}, grace_s=0.5)
        assert [p.poll() for p in members] == [None] * 2
    finally:
        _spare(members)


def test_a_command_to_type_is_not_cut_into_lines_on_stderr() -> None:
    """Pasted in parts, it ended only some of the processes."""
    command = "kill -9 " + " ".join(str(n) for n in range(100000, 100030))
    code = f"import os, sys; from openral_cli.deploy_sim import _say; os.close(1);_say({command!r})"
    done = subprocess.run(
        [sys.executable, "-c", code], env={**os.environ, "COLUMNS": "80"}, capture_output=True,
        text=True, check=False, timeout=60,
    )  # fmt: skip
    assert command in done.stderr.splitlines(), done.stderr


def test_another_users_closed_home_does_not_end_the_check(tmp_path: Path) -> None:
    """Python 3.12's ``is_dir`` raises there: no real robot could start beside such a program."""
    if os.getuid() != 0:
        pytest.skip("only root can become another user")
    code = """
import os, sys
from openral_cli.deploy_sim import _is_driver
os.setuid(65534)
print(_is_driver([sys.argv[1]]))
"""
    home = tmp_path / "alice"
    (home / "openral_hal_vendor").mkdir(parents=True)
    home.chmod(0o700)
    program = str(home / "openral_hal_vendor/scripts/driver")
    done = subprocess.run(
        [sys.executable, "-c", code, program], capture_output=True, text=True, check=False
    )
    assert done.stdout.strip() == "True", done.stderr


def test_a_policy_that_ignores_the_request_is_named_and_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openral_cli import deploy_sim

    monkeypatch.setattr(deploy_sim, "_POLICY_ENDS_S", 0.5)
    kernel, vendor = (
        *_members(tmp_path, _KERNEL),
        *_members(tmp_path, _VENDOR, tagged=False),
    )
    deaf = (
        "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN);"
        "print(flush=True); time.sleep(60)"
    )
    env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
    policy = subprocess.Popen(
        [_RUNTIME, "-c", deaf], executable="/usr/bin/python3", env={**os.environ, **env},
        stdout=subprocess.PIPE,
    )  # fmt: skip
    assert policy.stdout is not None and policy.stdout.readline()
    try:
        with pytest.raises(ROSConfigError) as refused:
            deploy_sim._stop_leftover_graph(env, grace_s=0.5)
        text = str(refused.value)
        assert f"(pid {policy.pid}) got SIGINT and still runs: it may still move" in text
        assert f"To end it: kill -9 {policy.pid}\n" in text
        assert "was ended" not in text
        assert [p.poll() for p in (kernel, vendor, policy)] == [None] * 3
    finally:
        _spare([kernel, vendor, policy])


@pytest.mark.parametrize(
    "controller",
    [
        "/opt/ros/jazzy/lib/nav2_controller/controller_server",
        # Of a platform that brings its own navigation, OpenRAL starts only this one.
        "/ws/lib/openral_nav2_bringup/twist_to_action_relay_node.py",
    ],
)
def test_a_refused_start_says_that_an_old_navigation_goal_goes_on(
    tmp_path: Path, controller: str
) -> None:
    """Nav2 does not stop when the policy that sent the goal is gone."""
    from openral_cli.deploy_sim import _stop_leftover_graph

    members = [
        *_members(tmp_path, _KERNEL, _RUNTIME, controller),
        *_members(tmp_path, _VENDOR, tagged=False),
    ]
    try:
        with pytest.raises(ROSConfigError) as refused:
            _stop_leftover_graph({"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}, grace_s=0.5)
        said = f"navigation of the old deploy (pid {members[2].pid}) still runs"
        assert said in str(refused.value)
        assert [members[k].poll() for k in (0, 2, 3)] == [None] * 3
    finally:
        _spare(members)


def test_an_older_versions_policy_node_is_ended_too(tmp_path: Path) -> None:
    """It hung, was asked once, and commanded the robot on beside the new graph."""
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    members = _members(tmp_path, _KERNEL, "/ws/lib/openral_rskill_ros/rskill_runner_node")
    try:
        env = {"ROS_DOMAIN_ID": _DOMAIN, _ROOT: str(tmp_path)}
        assert _kill_orphan_openral_graph_processes(env, before_start=True) == 2
    finally:
        _spare(members)
