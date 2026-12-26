"""What a dashboard's ``ros2`` / ``openral`` commands do once the dashboard is gone.

A real process runs the dashboard's own code and is ended while the command it started still
waits for its receiver, which then appears. Only the commands are doubles (a process boundary):
they wait like ros2cli does, and print before they act, as ``ros2 topic pub`` does.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

_COMMAND = """#!{python}
import os, sys, time
if sys.argv[1:3] == ['topic', 'info']:
    print('Subscription count: 0'); sys.exit()
open({waiting!r}, 'a').write(f'{{os.getpid()}}\\n')
end = time.monotonic() + 20
while not os.path.exists({receiver!r}):
    if time.monotonic() > end:
        sys.exit(1)
    time.sleep(0.02)
print('publishing #1', flush='PYTHONUNBUFFERED' in os.environ)
open({acted!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')
"""


def _wait_until(ready: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while not ready():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def _acts_after_the_dashboard(tmp_path: Path, call: str, end: signal.Signals) -> str:
    """Run ``call``, end the dashboard while its command waits; what the command then did."""
    waiting, receiver, acted = (tmp_path / n for n in ("waiting", "receiver", "acted"))
    for name in ("ros2", "openral"):
        command = tmp_path / name
        command.write_text(
            _COMMAND.format(
                python=sys.executable,
                waiting=str(waiting),
                receiver=str(receiver),
                acted=str(acted),
            )
        )
        command.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    env.pop("PYTHONUNBUFFERED", None)  # an operator's shell: a print into the broken pipe is kept
    dashboard = subprocess.Popen(
        [
            sys.executable,
            "-c",
            # As in a terminal: a shell starts a background job (CI's test groups) with it ignored.
            "import asyncio, signal\n"
            "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
            "from openral_observability.dashboard import app\n"
            "from openral_observability.dashboard.remote_auth import Principal\n"
            f"asyncio.run(app.{call})\n",
        ],
        env=env,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # its own terminal: Ctrl+C reaches the whole group
    )
    try:
        assert _wait_until(lambda: waiting.exists() and "\n" in waiting.read_text(), 30)
        if end is signal.SIGINT:
            os.killpg(dashboard.pid, end)
        else:
            dashboard.send_signal(end)
        dashboard.wait(timeout=20)
        time.sleep(0.2)
        receiver.touch()  # the robot appears only now
        # The whole line: the file is there a moment before the text in it.
        _wait_until(lambda: acted.exists() and acted.read_text().endswith("\n"), 2.0)
        return acted.read_text() if acted.exists() else ""
    finally:
        if dashboard.poll() is None:
            dashboard.kill()
            dashboard.wait()


@pytest.mark.skipif(sys.platform != "linux", reason="PR_SET_PDEATHSIG is Linux only")
@pytest.mark.parametrize("end", [signal.SIGKILL, signal.SIGTERM])
@pytest.mark.parametrize(
    "call",
    [
        "_estop_reset_response()",
        "_jog_service_response('/openral/jog_start')",
        "_jog_step_response('ab', 'joint1', 0.01)",
        "_prompt_response('go')",
        "_skill_execute_response('acme/pick', '{}', actor='me')",
        "_announce_operator_action('estop', Principal(role='operator', mode='local'), 'me')",
    ],
)
def test_no_command_acts_once_the_dashboard_is_gone(
    tmp_path: Path, call: str, end: signal.Signals
) -> None:
    assert _acts_after_the_dashboard(tmp_path, call, end) == ""


@pytest.mark.parametrize("end", [signal.SIGKILL, signal.SIGINT])
def test_an_estop_on_its_way_still_arrives(tmp_path: Path, end: signal.Signals) -> None:
    """The exception: a stop that comes late is safe, one that is lost is not. SIGINT is Ctrl+C
    in the dashboard's terminal, which the publisher must not get either."""
    sent = _acts_after_the_dashboard(tmp_path, "_estop_trigger_response()", end)
    assert "/openral/estop std_msgs/msg/Empty" in sent
    assert "--max-wait-time-secs 20.0 --times 200" in sent, "and it ends by itself"
