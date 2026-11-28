"""``_run_launch`` forwards a hang-up (closed ssh session) to the launch group."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time

from openral_cli import deploy_sim


def test_sighup_stops_the_launch_group(monkeypatch):
    monkeypatch.setenv("OPENRAL_SKIP_ORPHAN_REAP", "1")  # no argv-signature sweep
    spawned: list[subprocess.Popen[bytes]] = []

    def fake_spawn(argv, env):
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
        )
        spawned.append(proc)
        return proc

    monkeypatch.setattr(deploy_sim, "_spawn_launch", fake_spawn)
    prev = signal.getsignal(signal.SIGHUP)
    timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGHUP))
    timer.start()
    start = time.monotonic()
    try:
        deploy_sim._run_launch(["x"], {}, grace_s=2.0)
        assert time.monotonic() - start < 15
        assert spawned[0].poll() is not None
        assert signal.getsignal(signal.SIGHUP) == prev
    finally:
        timer.cancel()
        for p in spawned:
            if p.poll() is None:
                p.kill()
                p.wait()
        signal.signal(signal.SIGHUP, prev)
