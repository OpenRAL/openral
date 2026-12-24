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
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

#: This run's own ROS domain: another run on this machine may be at the same test.
_DOMAIN = str(110 + os.getpid() % 100)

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


def test_the_way_out_names_only_a_pid_that_can_be_signalled_from_here() -> None:
    from openral_cli import deploy_sim

    assert "`kill -INT 7`" in deploy_sim._way_out(7)
    assert "kill" not in deploy_sim._way_out(0)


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


def test_a_leftover_safety_kernel_without_a_launch_is_never_killed(tmp_path: Path) -> None:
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


def test_a_leftover_watchdog_and_estop_node_are_found(tmp_path: Path) -> None:
    """The new graph started beside them: two watchdogs of one name, one of them stale."""
    from openral_cli import deploy_sim

    lib = "/ws/install/lib"
    names = ("openral_safety_watchdog/deadman_watchdog_node.py",
             "openral_safety_watchdog/hardware_estop_node.py",
             "openral_human_estop/forwarder_node.py")  # fmt: skip
    nodes = [
        _node(tmp_path, tmp_path / str(i), name=f"{lib}/{name}") for i, name in enumerate(names)
    ]
    try:
        assert deploy_sim._stop_leftover_graph(_env(tmp_path), grace_s=5.0) == len(names)
        assert [n.wait(timeout=5) for n in nodes] == [0, 0, 0]  # each by its own SIGINT
    finally:
        for n in nodes:
            n.kill()
            n.wait()


def test_a_leftover_hal_lets_go_before_its_kernel_is_asked(tmp_path: Path) -> None:
    from openral_cli import deploy_sim

    timed = _NODE.replace("str(signum)", "str(time.time())")
    slow = timed.replace("sys.exit(0)", "time.sleep(1.0); sys.exit(0)")
    kernel = _node(tmp_path, tmp_path / "kernel", timed)
    hal = _node(tmp_path, tmp_path / "hal", slow, "install/lib/openral_hal_node/hal")
    try:
        assert deploy_sim._stop_leftover_graph(_env(tmp_path), grace_s=5.0) == 2
        asked = {n: float((tmp_path / f"{n}.got").read_text()) for n in ("kernel", "hal")}
        assert asked["kernel"] - asked["hal"] > 0.9
    finally:
        for p in (kernel, hal):
            p.kill()
            p.wait()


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
def test_one_ros_domain_is_held_by_one_deploy(checkout: Path, ending: str) -> None:
    """Both saw no leftover and an empty graph, and both kernels then ran on one domain."""
    from openral_cli import deploy_sim
    from openral_core.exceptions import ROSConfigError

    first = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from openral_cli import deploy_sim as d; h = d._reap_orphans_with_log();"
            "print('held', flush=True); sys.stdin.readline(); h.close();"
            "print('open', flush=True); sys.stdin.readline()",
        ],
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
        assert len(deploy_sim._graph_members({**_env(tmp_path), "ROS_DOMAIN_ID": spelling})) == 1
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
    assert deploy_sim._run_launch(argv, env, domain_hold=hold) == 7
    assert deploy_sim._run_launch(argv, env) == 0
