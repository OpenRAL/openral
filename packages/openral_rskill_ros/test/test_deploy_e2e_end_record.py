# SPDX-License-Identifier: Apache-2.0
"""What a real deploy leaves behind for the next one, for each way a launch can end.

A real ``launch`` service in a process of its own with the handlers of ``deploy_e2e.launch.py``
and two plain processes for nodes. The whole graph with the real kernel is in
``tests/integration/test_unplanned_end_live.py``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("launch")
pytest.importorskip("launch_ros")
pytest.importorskip("openral_core")

_LAUNCH_FILE = Path(__file__).resolve().parents[1] / "launch" / "deploy_e2e.launch.py"
_GRAPH = f"""
import importlib.util, sys
from launch import LaunchDescription, LaunchService
from launch.actions import EmitEvent, ExecuteProcess, OpaqueFunction
from launch.actions import RegisterEventHandler, TimerAction
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from openral_core.start_record import UnplannedEndRecord

spec = importlib.util.spec_from_file_location("deploy_e2e_end_record", {str(_LAUNCH_FILE)!r})
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)
runner = ExecuteProcess(cmd=["bash", "-c", sys.argv[1]], output="screen")
recorder = ExecuteProcess(cmd=["bash", "-c", sys.argv[2]], output="screen")


def refuse(context):
    if sys.argv[3] == "refuse":
        raise RuntimeError("FATAL: the deadman did not start")


def end(event, context):
    return EmitEvent(event=Shutdown(reason=f"the recorder exited {{event.returncode}}"))


note = sys.argv[4] if len(sys.argv) > 4 else None
record = deploy._EndRecord(UnplannedEndRecord("so101", "A1", path=note))
service = LaunchService()
service.include_launch_description(
    LaunchDescription(
        [
            *record.entities({{runner: "the runner"}}),
            runner,
            recorder,
            RegisterEventHandler(OnProcessExit(target_action=recorder, on_exit=end)),
            TimerAction(period=0.2, actions=[OpaqueFunction(function=refuse)]),
        ]
    )
)
sys.exit(service.run())
"""
_STAYS = "echo up; exec sleep 60"


@pytest.mark.parametrize(
    ("runner", "recorder", "more", "sig", "left"),
    [
        (_STAYS, _STAYS, "", signal.SIGINT, None),
        # A node that ends badly while a person's Ctrl+C ends the deploy changes nothing.
        ("trap 'kill -SEGV $$' INT; echo up; while :; do sleep 0.1; done", _STAYS, "",
         signal.SIGINT, None),
        ("echo up; kill -SEGV $$", _STAYS, "", signal.SIGINT, "the runner exited -11"),
        ("echo up", _STAYS, "", signal.SIGINT, "the runner exited 0"),
        (_STAYS, "exit 3", "", None, "the recorder exited 3"),
        (_STAYS, _STAYS, "refuse", None, "FATAL: the deadman did not start"),
        (_STAYS, _STAYS, "", signal.SIGKILL, "was killed, or the computer went down"),
        (_STAYS, _STAYS, "", signal.SIGTERM, "was killed, or the computer went down"),
    ],
    ids=["ctrl-c", "ctrl-c, then a crash", "crash, then ctrl-c", "exit, then ctrl-c",
         "a node ends the graph", "refused", "kill -9", "kill"],
)  # fmt: skip
def test_only_a_person_ends_a_deploy_as_planned(
    runner: str, recorder: str, more: str, sig: int | None, left: str | None, tmp_path: Path
) -> None:
    env = {**os.environ, "XDG_STATE_HOME": str(tmp_path), "ROS_LOG_DIR": str(tmp_path / "ros")}
    log = tmp_path / "launch.log"
    with log.open("wb") as out:
        launch = subprocess.Popen(
            [sys.executable, "-c", _GRAPH, runner, recorder, more],
            env=env, stdout=out, stderr=out, start_new_session=True,
        )  # fmt: skip
    try:
        if sig is not None:
            until = time.monotonic() + 60.0
            while "] up" not in log.read_text() and "process has" not in log.read_text():
                assert time.monotonic() < until and launch.poll() is None, log.read_text()
                time.sleep(0.1)
            time.sleep(1.0)
            launch.send_signal(sig)
        launch.wait(60.0)
    finally:
        launch.kill()
        launch.wait()
    notes = [note.read_text() for note in (tmp_path / "openral" / "safety").iterdir()]
    if left is None:
        assert notes == [], log.read_text()
    else:
        assert len(notes) == 1
        assert left in notes[0], log.read_text()


_CLI = """
import os, sys
from pathlib import Path
from openral_cli.deploy_sim import _run_launch

_run_launch([sys.executable, "-c", *sys.argv[1:]], dict(os.environ), end_note=Path(sys.argv[-1]))
"""


@pytest.mark.parametrize(
    ("runner", "signals", "left"),
    [
        (_STAYS, [signal.SIGINT], None),
        (_STAYS, [signal.SIGINT, signal.SIGHUP], None),  # Ctrl+C, then the window is closed
        (_STAYS, [signal.SIGTERM, signal.SIGINT], "ended by SIGTERM"),
        (_STAYS, [signal.SIGHUP], "the terminal was closed or the connection lost"),
        ("echo up; kill -SEGV $$", [signal.SIGTERM], "the runner exited -11"),
    ],
    ids=["ctrl-c", "ctrl-c, then hang-up", "SIGTERM, then ctrl-c", "hang-up", "crash, SIGTERM"],
)
def test_openral_deploy_run_tells_a_person_from_a_machine(
    runner: str, signals: list[signal.Signals], left: str | None, tmp_path: Path
) -> None:
    """The launch gets SIGINT for each of them."""
    env = {**os.environ, "XDG_STATE_HOME": str(tmp_path), "ROS_LOG_DIR": str(tmp_path / "ros")}
    env["OPENRAL_SKIP_ORPHAN_REAP"] = "1"
    folder = tmp_path / "openral" / "safety"
    log = tmp_path / "launch.log"
    with log.open("wb") as out:
        cli = subprocess.Popen(
            [sys.executable, "-c", _CLI, _GRAPH, runner, _STAYS, "",
             str(folder / "so101@A1.stop.17.unplanned")],
            env=env, stdout=out, stderr=out, start_new_session=True,
        )  # fmt: skip
    try:
        until = time.monotonic() + 60.0
        while log.read_text().count("] up") < 2:
            assert time.monotonic() < until and cli.poll() is None, log.read_text()
            time.sleep(0.1)
        time.sleep(1.0)
        for sig in signals:
            cli.send_signal(sig)
            time.sleep(0.05)
        cli.wait(60.0)
    finally:
        cli.kill()
        cli.wait()
    notes = [note.read_text() for note in folder.glob("so101@A1.stop.*.unplanned")]
    assert len(notes) == (left is not None), log.read_text()
    assert left is None or left in notes[0]


def test_a_deploy_that_cannot_leave_a_note_starts_nothing(tmp_path: Path) -> None:
    (tmp_path / "openral").write_text("a file where the folder belongs")
    done = subprocess.run(
        [sys.executable, "-c", _GRAPH, _STAYS, _STAYS, ""],
        env={**os.environ, "XDG_STATE_HOME": str(tmp_path), "ROS_LOG_DIR": str(tmp_path / "ros")},
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    shown = done.stdout + done.stderr
    assert done.returncode == 1, shown
    assert "nothing is started" in shown
    assert "process started" not in shown
