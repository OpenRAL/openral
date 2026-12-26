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


def _members(tmp_path: Path, *exes: str, tagged: bool = True) -> list[subprocess.Popen[bytes]]:
    """Real processes with the command lines that ROS gives such programs."""
    env = {**os.environ, "ROS_DOMAIN_ID": _DOMAIN}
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
            found.append(subprocess.Popen([str(path), "60"], executable=_SLEEP, env=env))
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
