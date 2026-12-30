"""Whether ``openral deploy run --initial-task`` may move a robot by itself."""

from __future__ import annotations

import dataclasses
import fcntl
import os
import pty
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from openral_cli import deploy_sim
from openral_core import start_record
from openral_core.start_record import StartRecord, UnplannedEndRecord, start_record_path

_ASK = (
    "import sys; from openral_core.start_record import started_by_a_person; "
    "print('PERSON' if started_by_a_person() else 'NOBODY')"
)


def _on_a_terminal(argv: list[str], typed: str = "", home: Path | None = None) -> str:
    """Run ``argv`` as the leader of a new terminal, type ``typed``, return what it showed."""
    pid, fd = pty.fork()
    if pid == 0:
        os.execvpe(argv[0], argv, {**os.environ, **({"HOME": str(home)} if home else {})})
    if typed:
        os.write(fd, typed.encode())
    shown = b""
    while True:
        try:
            chunk = os.read(fd, 4096)
        except OSError:  # the terminal closed
            break
        if not chunk:
            break
        shown += chunk
    os.waitpid(pid, 0)
    return shown.decode(errors="replace")


@pytest.fixture
def ask(tmp_path: Path) -> str:
    script = tmp_path / "ask.py"
    script.write_text(_ASK)
    return f"{sys.executable} {script}"


def test_a_command_typed_at_a_shell_is_a_persons(ask: str, tmp_path: Path) -> None:
    assert "PERSON" in _on_a_terminal(["bash", "-i"], f"{ask}\nexit\n", tmp_path)


def test_a_script_a_person_typed_is_a_persons(ask: str, tmp_path: Path) -> None:
    (tmp_path / "run.sh").write_text(f"{ask}\ntrue\n")
    assert "PERSON" in _on_a_terminal(["bash", "-i"], f"bash {tmp_path}/run.sh\nexit\n", tmp_path)


def test_a_supervised_command_with_a_terminal_is_nobodys(ask: str, tmp_path: Path) -> None:
    """``tty: true`` in a compose file, ``TTYPath`` in a systemd unit."""
    assert "NOBODY" in _on_a_terminal(ask.split())
    assert "NOBODY" in _on_a_terminal(["bash", "-c", f"{ask}; true"])
    (tmp_path / ".bashrc").write_text(f"{ask}\n")  # an automatic login after a power cut
    assert "NOBODY" in _on_a_terminal(["bash", "-i"], "exit\n", tmp_path)


def _start(path: Path) -> str | None:
    return StartRecord(path).begin(by_person=True)


def _clean(path: Path) -> None:
    path.write_text("clear\n")


def test_only_a_person_after_a_clean_run_gets_a_go(tmp_path: Path) -> None:
    path = tmp_path / "state" / "robot.start"
    assert _start(path), "the first start: nothing says how an earlier run ended"
    assert _start(path), "a run that was killed"
    _clean(path)
    assert StartRecord(path).begin(by_person=False), "a supervisor"
    _clean(path)
    assert _start(path) is None
    assert StartRecord(path).take_go()
    assert not StartRecord(path).take_go(), "a restarted node sends the prompt again"
    path.write_bytes(b"\xff\x00")  # a torn write
    assert _start(path)


def test_a_stop_voids_the_go_on_disk_or_at_least_in_memory(tmp_path: Path) -> None:
    path = tmp_path / "state" / "robot.start"
    path.parent.mkdir()
    for on_disk in (True, False):
        _clean(path)
        assert _start(path) is None
        reasoner = StartRecord(path)
        if on_disk:
            reasoner.revoke()
            assert not StartRecord(path).take_go(), "a reasoner that restarts finds no go"
        else:
            (path.parent / f"{path.name}.tmp").mkdir()  # the write fails
            with pytest.raises(OSError):
                reasoner.revoke()
            (path.parent / f"{path.name}.tmp").rmdir()
        assert not reasoner.take_go()


def test_a_go_never_used_is_not_kept_for_the_next_start(tmp_path: Path) -> None:
    path = tmp_path / "robot.start"
    _clean(path)
    assert _start(path) is None
    assert _start(path)


@pytest.mark.parametrize(
    ("graph", "sig", "clean"),
    [
        ("ends unlatched when asked", signal.SIGINT, True),
        ("ends unlatched when asked", signal.SIGTERM, False),  # docker, systemd, a shutdown
        ("ends unlatched when asked", signal.SIGHUP, False),  # the session dropped
        ("ends without a word", signal.SIGINT, False),  # crashed, killed, or still latched
        ("its reasoner was gone before", signal.SIGINT, False),
        ("shuts down by itself", None, False),  # a node died
    ],
)
def test_how_a_launch_ended_decides_the_next_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph: str,
    sig: signal.Signals | None,
    clean: bool,
) -> None:
    monkeypatch.setenv("OPENRAL_SKIP_ORPHAN_REAP", "1")
    path = tmp_path / "robot.start"
    up = tmp_path / "up"
    record = StartRecord(path)
    record.begin(by_person=False)
    word = f"StartRecord({str(path)!r}).ended()"
    before = word if graph in ("its reasoner was gone before", "shuts down by itself") else ""
    after = word if graph == "ends unlatched when asked" else ""
    wait = "" if sig is None else "time.sleep(60)"
    child = (
        "import pathlib, time\nfrom openral_core.start_record import StartRecord\n"
        f"try:\n    {before or 'pass'}\n"
        f"    pathlib.Path({str(up)!r}).touch()\n    {wait or 'pass'}\n"
        f"except KeyboardInterrupt:\n    {after or 'pass'}\n"
    )

    def _signal_when_up(sig: signal.Signals) -> None:
        while not up.exists():
            time.sleep(0.01)
        os.kill(os.getpid(), sig)

    if sig is not None:
        threading.Thread(target=_signal_when_up, args=(sig,), daemon=True).start()
    deploy_sim._run_launch(
        [sys.executable, "-c", child], dict(os.environ), grace_s=10.0, start_record=record
    )
    assert (_start(path) is None) is clean, path.read_text()


def test_deploy_run_hands_the_launch_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A real deploy says how it started; a sim keeps no record and acts as before."""
    from openral_cli.deploy_sim import resolve_launch_invocation, run_launch_invocation

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("OPENRAL_UNIT_SERIAL", "unit-7")
    ran: list[list[str]] = []

    def _run_launch(argv: list[str], env: dict[str, str], **_kwargs: object) -> int:
        ran.append(argv)
        return 0

    monkeypatch.setattr(deploy_sim, "_run_launch", _run_launch)
    for mode in ("real", "sim"):
        invocation = resolve_launch_invocation(
            config=None,
            robot_override="so100_follower",
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_mode=mode,
            hal_param_overrides={"port": "/dev/ttyUSB0"} if mode == "real" else None,
            initial_task_prompt="pick the cube",
        )
        assert run_launch_invocation(invocation, run_preflight=False) == 0
    real, sim = ran
    [note] = [a.partition(":=")[2] for a in real if a.startswith("unplanned_end_file:=")]
    assert Path(note).match("openral/safety/so100_follower@unit-7.stop.*.unplanned")
    assert not any(a.startswith("unplanned_end_file") for a in sim)
    [record] = [a for a in real if a.startswith("start_record_file:=")]
    path = Path(record.split(":=")[1])
    assert path == tmp_path / "openral" / "deploy" / "so100_follower@unit-7.start"
    assert path.read_text() == "wait\n", "pytest is not a person at a shell"
    assert "waits for an operator" in " ".join(capsys.readouterr().out.split())
    assert not any(a.startswith("start_record_file") for a in sim)


@pytest.mark.parametrize(
    ("kernel", "go"),
    [
        (f"{'openral-stop-record 1 clear':<62} c", True),
        (f"{'openral-stop-record 1 clear':<62} ", False),  # its last byte is lost
        (f"{'openral-stop-record 1 clear':<62} r", False),  # the disk cut a clear short
        (f"{'openral-stop-record 1 stopped external_estop':<62} s", False),
        (f"{'openral-stop-record 1 running':<62} r", False),  # it was killed
        ("", False),
        (None, False),  # a first start, or a lost file: the kernel comes up latched
    ],
)
def test_no_go_when_the_safety_kernel_comes_up_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kernel: str | None, go: bool
) -> None:
    """The robot was stopped after the reasoner had ended: only the kernel's record knows."""
    from openral_cli.deploy_sim import resolve_launch_invocation

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("OPENRAL_UNIT_SERIAL", "unit-7")
    monkeypatch.setattr(start_record, "started_by_a_person", lambda: True)  # the terminal
    invocation = resolve_launch_invocation(
        config=None,
        robot_override="so100_follower",
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_mode="real",
        hal_param_overrides={"port": "/dev/ttyUSB0"},
        initial_task_prompt="pick the cube",
    )
    # A manifest may carry another name than its folder (openarm: openarm_v2); the kernel's
    # file goes by the manifest's.
    invocation = dataclasses.replace(invocation, robot_manifest_name="so100_v2")
    path = start_record_path("so100_follower", "unit-7")
    path.parent.mkdir(parents=True)
    _clean(path)
    if kernel is not None:
        stop = tmp_path / "openral" / "safety" / "so100_v2@unit-7.stop"
        stop.parent.mkdir()
        stop.write_text(kernel)
    assert deploy_sim._begin_start_record(invocation) is not None
    assert StartRecord(path).take_go() is go


_CLEAR, _RUNNING, _STOPPED = (
    f"openral-stop-record 1 {word:<40} {word[0]}"
    for word in ("clear", "running", "stopped external_estop")
)


@pytest.mark.parametrize(
    ("serial", "own", "other", "other_text", "is_stopped"),
    [
        (None, "so101", "so101@A1", _RUNNING, True),  # stopped or crashed with its serial
        (None, "so101", "so101@A1", _STOPPED, True),
        ("A1", "so101@A1", "so101", _STOPPED, True),  # and the other way round
        (None, "so101", "so101@A1", _CLEAR, False),
        (None, "so101", "so101@A1", _CLEAR[:-1], True),  # damaged
        (None, "so101", "so101_bench@A1", _STOPPED, False),  # another model
        ("A1", "so101@A1", "so101@B2", _STOPPED, False),  # another arm of this model
        (None, "so101", "so101-A1", _STOPPED, False),  # a robot whose name goes on
        (None, "so101", "so101-A1@B2", _STOPPED, False),
    ],
)
def test_a_stop_under_the_robots_other_name_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    serial: str | None,
    own: str,
    other: str,
    other_text: str,
    is_stopped: bool,
) -> None:
    """Stopped as so101 A1, then started without the serial: the old clear is not enough."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    folder = tmp_path / "openral" / "safety"
    folder.mkdir(parents=True)
    mine, theirs = folder / f"{own}.stop", folder / f"{other}.stop"
    mine.write_text(_CLEAR)
    theirs.write_text(other_text)
    os.utime(mine, (3000, 3000))  # newer says nothing: the clock may have been set back
    os.utime(theirs, (2000, 2000))
    assert start_record.kernel_ended_stopped("so101", serial) is is_stopped
    theirs.unlink()  # what the kernel does with it when a person resets the robot
    assert not start_record.kernel_ended_stopped("so101", serial)
    mine.unlink()  # no record of its own: stopped anyway
    assert start_record.kernel_ended_stopped("so101", serial)


def test_only_a_deploy_that_a_person_ended_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernel of a deploy whose skill runner crashed ends clean: only the deploy knows."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    folder = tmp_path / "openral" / "safety"
    folder.mkdir(parents=True)
    for clear in ("so101", "so101@A1", "so101@B2", "so101_bench"):
        (folder / f"{clear}.stop").write_text(_CLEAR)

    asked = UnplannedEndRecord("so101", "A1")
    asked.begin()
    assert start_record.unplanned_ends("so101", "A1") == [asked.path], "killed from here on"
    with asked.path.open() as running, pytest.raises(BlockingIOError):
        fcntl.flock(running, fcntl.LOCK_EX | fcntl.LOCK_NB)  # what the kernel's reset asks
    asked.ended_as_asked()
    assert not start_record.kernel_ended_stopped("so101", "A1")

    crashed = UnplannedEndRecord("so101", "A1")
    crashed.begin()
    crashed.note("the skill runner\nexited -11 \u2013 " + "x" * 300)
    crashed.note("Ctrl+C")
    crashed.ended_as_asked()
    (line,) = crashed.path.read_text(encoding="ascii").splitlines()
    assert line.startswith("the skill runner exited -11 ? xxx")
    assert len(line) < 200
    unnamed = UnplannedEndRecord("so101", None)
    unnamed.begin()
    # Under both names, the oldest first; no other robot is stopped for it.
    assert start_record.unplanned_ends("so101", "A1") == [crashed.path, unnamed.path]
    assert start_record.unplanned_ends("so101", None) == [crashed.path, unnamed.path]
    assert start_record.unplanned_ends("so101", "B2") == [unnamed.path]
    assert start_record.unplanned_ends("so101_bench", None) == []
    assert start_record.kernel_ended_stopped("so101", "A1")
    for note in (crashed.path, unnamed.path):
        note.unlink()  # what the kernel does with them when a person resets the robot
    assert not start_record.kernel_ended_stopped("so101", "A1")


def test_no_stop_waits_for_the_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The launch writes the reason of a crash before it ends the graph, on any slow disk."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    notes = [UnplannedEndRecord("so101", serial) for serial in ("A1", "B2")]
    for note in notes:
        note.begin()

    def _slow_disk(_fd: int) -> None:
        raise AssertionError("a disk that hangs would keep the robot running")

    monkeypatch.setattr(os, "fsync", _slow_disk)
    notes[0].note("the deadman exited -11")
    start_record.end_unplanned(notes[1].path, "the terminal was closed")
    assert "deadman" in notes[0].path.read_text()


@pytest.mark.parametrize("before", ["nothing", "the note", "a crash"])
def test_a_note_outlasts_the_launch_that_would_delete_it(
    before: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    launch = UnplannedEndRecord("so101", "A1")
    if before != "nothing":
        launch.begin()
    if before == "a crash":
        launch.note("the skill runner exited -11")
    start_record.end_unplanned(launch.path, "ended by SIGTERM")
    launch.ended_as_asked()
    [note] = start_record.unplanned_ends("so101", "A1")
    assert ("runner" if before == "a crash" else "SIGTERM") in note.read_text()


def test_an_error_of_the_cli_is_no_planned_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It ends the launch with SIGINT, as Ctrl+C does."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("OPENRAL_SKIP_ORPHAN_REAP", "1")
    note = UnplannedEndRecord("so101", "A1").path
    up = tmp_path / "up"
    launch = (
        "import pathlib, time\nfrom openral_core.start_record import UnplannedEndRecord\n"
        f"record = UnplannedEndRecord('so101', 'A1', path={str(note)!r})\nrecord.begin()\n"
        f"pathlib.Path({str(up)!r}).touch()\n"
        "try:\n    time.sleep(60)\nexcept KeyboardInterrupt:\n    record.ended_as_asked()\n"
    )

    def _fails(_pid: int, _tag: str) -> None:
        while not up.exists():
            time.sleep(0.01)
        raise RuntimeError("no more processes")

    monkeypatch.setattr(deploy_sim, "_spawn_orphan_guard", _fails)
    with pytest.raises(RuntimeError):
        deploy_sim._run_launch(
            [sys.executable, "-c", launch], dict(os.environ), orphan_guard=True, end_note=note
        )
    [kept] = start_record.unplanned_ends("so101", "A1")
    assert kept.read_text() == "openral deploy run failed: RuntimeError: no more processes\n"


def test_a_deploy_that_cannot_keep_its_note_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    (tmp_path / "openral").write_text("a file where the folder belongs")
    with pytest.raises(OSError):
        UnplannedEndRecord("so101", "A1").begin()


@pytest.mark.parametrize("serial", ["A1", None], ids=["own record", "record of the other name"])
@pytest.mark.parametrize("kind", ["symlink", "pipe", "folder"])
def test_only_a_file_says_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, serial: str | None, kind: str
) -> None:
    """The kernel follows no symbolic link either: it would start stopped, after a go."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    record = start_record.stop_record_path("so101", "A1")
    record.parent.mkdir(parents=True)
    for clear in (record, start_record.stop_record_path("so101", None)):
        clear.write_text(_CLEAR)
    assert not start_record.kernel_ended_stopped("so101", serial)
    moved = record.rename(tmp_path / "moved.stop")
    if kind == "symlink":
        record.symlink_to(moved)
    elif kind == "pipe":
        os.mkfifo(record)
    else:
        record.mkdir()
    assert start_record.kernel_ended_stopped("so101", serial)


def test_two_units_never_share_a_record() -> None:
    """A dash is legal in both names, and so is an ``@`` in a robot's."""
    units = [("so101", "A1-B2"), ("so101-A1", "B2"), ("so101-A1-B2", None), ("so101@A1-B2", None)]
    for record in (start_record_path, start_record.stop_record_path):
        assert len({record(robot, serial) for robot, serial in units}) == len(units)


_FULL = """
import contextlib, resource, signal, sys
from openral_core.start_record import StartRecord
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))  # as a full disk: no byte can be written
with contextlib.suppress(OSError):
    getattr(StartRecord(sys.argv[1]), sys.argv[2])(**eval(sys.argv[3]))
"""


@pytest.mark.parametrize(
    ("word", "call", "kwargs"),
    [("clear", "begin", "{'by_person': True}"), ("go", "revoke", "{}"), ("go", "take_go", "{}")],
)
def test_a_full_disk_leaves_no_old_word_behind(
    tmp_path: Path, word: str, call: str, kwargs: str
) -> None:
    """Run 1 ends clean, the disk is full at run 2, which crashes: run 3 must ask."""
    path = tmp_path / "robot.start"
    path.write_text(f"{word}\n")
    subprocess.run([sys.executable, "-c", _FULL, str(path), call, kwargs], check=True, timeout=60)
    assert not StartRecord(path).take_go()
    assert _start(path), "how the last run ended is not known"


def test_a_read_only_disk_makes_the_next_start_ask(
    tmp_path: Path,
) -> None:
    """The old word cannot even be deleted: said aloud, and not believed."""
    path = tmp_path / "robot.start"
    _clean(path)
    if subprocess.run(["unshare", "-rm", "true"], check=False).returncode:
        pytest.skip("no mount namespace on this host")
    script = (
        f"mount --bind {tmp_path} {tmp_path} && mount -o remount,bind,ro {tmp_path} && "
        f"{sys.executable} -c 'from openral_core.start_record import StartRecord as R\n"
        f'r = R("{path}")\n'
        "try:\n    r.begin(by_person=True)\nexcept OSError:\n    print(r.is_stale())'"
    )
    done = subprocess.run(
        ["unshare", "-rm", "sh", "-c", script], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "True", done.stderr
    assert path.read_text() == "clear\n"
    assert _start(path), "the next start, with the disk writable again"
    assert not StartRecord(path).is_stale(), "a word that could be written counts again"
    _clean(path)
    assert _start(path) is None
