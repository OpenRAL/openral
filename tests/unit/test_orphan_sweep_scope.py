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
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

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


# --- what a new deploy may do to a graph it finds running ---

_CLI = """
import os, sys
from openral_cli import deploy_sim
sys.exit(deploy_sim._run_launch(
    [sys.executable, "-c", {node!r}, {up!r}, "openral_safety_kernel/safety_kernel_node"],
    {{**os.environ, "ROS_DOMAIN_ID": "93", "OPENRAL_DEPLOY_GRAPH_ROOT": {root!r}}}))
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
    return {"ROS_DOMAIN_ID": "93", "OPENRAL_DEPLOY_GRAPH_ROOT": str(root)}


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch) -> Path:
    """This checkout, on a domain no graph of this host runs on: what a new deploy sweeps."""
    from openral_cli import deploy_sim

    monkeypatch.setenv("ROS_DOMAIN_ID", "93")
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


def test_a_second_deploy_refuses_a_running_one_and_touches_nothing(
    tmp_path: Path, checkout: Path
) -> None:
    """The start-up sweep SIGKILLed a live robot's kernel and HAL, then took its place."""
    from openral_cli import deploy_sim
    from openral_core.exceptions import ROSConfigError

    up = tmp_path / "up"
    cli = subprocess.Popen(
        [sys.executable, "-c", _CLI.format(node=_NODE, up=str(up), root=str(checkout))]
    )
    try:
        _until(up)
        with pytest.raises(ROSConfigError, match="already runs this robot's graph"):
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


def test_a_crashed_deploys_leftover_is_asked_to_end_first(tmp_path: Path, checkout: Path) -> None:
    from openral_cli import deploy_sim

    kernel = _node(checkout, tmp_path / "up")
    try:
        deploy_sim._reap_orphans_with_log()
        assert kernel.wait(timeout=5) == 0
        assert (tmp_path / "up.got").read_text() == str(int(signal.SIGINT))
    finally:
        kernel.kill()
        kernel.wait()


def test_a_leftover_safety_kernel_is_never_killed(tmp_path: Path) -> None:
    """A HAL that hangs is; a kernel that hangs stops the new deploy, and is named."""
    from openral_cli import deploy_sim
    from openral_core.exceptions import ROSConfigError

    deaf = _NODE.replace("SIGINT, end", "SIGINT, signal.SIG_IGN")
    kernel = _node(tmp_path, tmp_path / "kernel", deaf)
    hal = _node(tmp_path, tmp_path / "hal", deaf, "install/lib/openral_hal_node/hal")
    try:
        with pytest.raises(ROSConfigError, match=f"does not end: pid {kernel.pid} "):
            deploy_sim._stop_leftover_graph(_env(tmp_path), grace_s=0.5)
        assert hal.wait(timeout=5) == -signal.SIGKILL
        assert kernel.poll() is None
    finally:
        for p in (kernel, hal):
            p.kill()
            p.wait()
