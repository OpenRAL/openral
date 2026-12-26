"""The orphan sweep only ever reaps this CLI's own graph: same domain, same checkout (#418).

On Spark (2026-10-17) two sessions ran deploy sims from different worktrees on the same
host. The argv sweep (``_kill_orphan_openral_graph_processes``) matched every deploy graph
of the user, so one session's deploy start or exit could SIGKILL the other's live graph.
It now requires the process's own environment to carry this graph's ``ROS_DOMAIN_ID`` and
checkout (``OPENRAL_DEPLOY_GRAPH_ROOT``, set on every launch env). Real processes: three
fake graph members differing only in domain and checkout.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from openral_core.exceptions import ROSConfigError

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the sweep reads /proc")


def _fake_member(domain: str, root: str) -> subprocess.Popen[bytes]:
    env = {**os.environ, "ROS_DOMAIN_ID": domain, "OPENRAL_DEPLOY_GRAPH_ROOT": root}
    # The needle sits in argv, as a real `ros2 launch ... deploy_e2e.launch.py` has it.
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "deploy_e2e.launch.py"], env=env
    )


def test_the_sweep_spares_other_domains_and_other_checkouts(tmp_path: Path) -> None:
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    mine_root, other_root = str(tmp_path / "wt-a"), str(tmp_path / "wt-b")
    mine = _fake_member("91", mine_root)
    other_domain = _fake_member("92", mine_root)
    other_checkout = _fake_member("91", other_root)
    members = (mine, other_domain, other_checkout)
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not all(
            b"deploy_e2e" in Path(f"/proc/{p.pid}/cmdline").read_bytes() for p in members
        ):
            time.sleep(0.01)
        env = {"ROS_DOMAIN_ID": "91", "OPENRAL_DEPLOY_GRAPH_ROOT": mine_root}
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
_DEADMAN = "/ws/install/lib/openral_safety_watchdog/deadman_watchdog_node.py"
_KERNEL = "/ws/install/lib/openral_safety_kernel/safety_kernel_node"


def _members(root: str | None, *cmdlines: str) -> list[subprocess.Popen[bytes]]:
    env = {**os.environ, "ROS_DOMAIN_ID": "91"}
    env.pop(_ROOT, None)
    if root is not None:
        env[_ROOT] = root
    code = "import time; time.sleep(60)"
    found = [subprocess.Popen([sys.executable, "-c", code, c], env=env) for c in cmdlines]
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not all(
        c.encode() in Path(f"/proc/{p.pid}/cmdline").read_bytes()
        for p, c in zip(found, cmdlines, strict=True)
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
    members = _members(str(tmp_path), *sources, hal_exe)  # the sources have the lower pids
    hal = members[-1]
    order: list[tuple[int, bool]] = []
    real_kill = os.kill

    def watch(pid: int, signum: int) -> None:
        order.append((pid, hal.poll() is None))
        real_kill(pid, signum)

    monkeypatch.setattr(os, "kill", watch)
    try:
        env = {"ROS_DOMAIN_ID": "91", _ROOT: str(tmp_path)}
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
    """One this sweep does not know, or may not end: only these nodes can still stop it."""
    from openral_cli.deploy_sim import _kill_orphan_openral_graph_processes

    root = None if by_hand else str(tmp_path)
    members = [*_members(str(tmp_path), _KERNEL, _DEADMAN), *_members(root, driver_exe)]
    kernel, deadman, driver = members
    env = {"ROS_DOMAIN_ID": "91", _ROOT: str(tmp_path)}
    try:
        assert _kill_orphan_openral_graph_processes(env) == 0
        assert [p.poll() for p in members] == [None] * 3
        assert str(driver.pid) in capsys.readouterr().out
        with pytest.raises(ROSConfigError, match=str(driver.pid)):  # no new deploy beside them
            _kill_orphan_openral_graph_processes(env, before_start=True)
        assert [p.poll() for p in members] == [None] * 3
        driver.kill()
        driver.wait()
        assert _kill_orphan_openral_graph_processes(env) == 2
        assert [kernel.wait(timeout=5), deadman.wait(timeout=5)] == [-9, -9]
    finally:
        for p in members:
            p.kill()
            p.wait()
