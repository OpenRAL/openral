# SPDX-License-Identifier: Apache-2.0
"""``never_block_on_output``: a process whose output nobody reads keeps running."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path

_PRINTS = """
import logging, sys
from openral_observability.logging import never_block_on_output
never_block_on_output()
logging.basicConfig(stream=sys.stderr)
for i in range(int(sys.argv[1])):
    print("line", i)
    logging.error("error %d", i)
open(sys.argv[2], "w").write("done")
"""


def test_an_unread_pipe_costs_lines_not_the_process(tmp_path: Path) -> None:
    done = tmp_path / "done"
    read, write = os.pipe()
    argv = [sys.executable, "-c", _PRINTS, "20000", str(done)]
    subprocess.run(argv, stdout=write, stderr=write, timeout=60, check=True)
    os.close(write)
    os.close(read)
    assert done.read_text() == "done"


def test_text_from_before_does_not_block_on_a_full_pipe(tmp_path: Path) -> None:
    """``print`` to a pipe is only buffered; somebody has to write it out."""
    done = tmp_path / "done"
    read, write = os.pipe()
    os.set_blocking(write, False)
    for size in (4096, 1):
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(write, b"x" * size)
    os.set_blocking(write, True)
    before = "print('from before')\n" + _PRINTS
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
    argv = [sys.executable, "-c", before, "3", str(done)]
    try:
        subprocess.run(
            argv, stdout=write, stderr=subprocess.DEVNULL, timeout=30, check=True, env=env
        )
    finally:
        os.close(write)
        os.close(read)
    assert done.read_text() == "done"


def test_text_from_before_is_not_lost(tmp_path: Path) -> None:
    argv = [sys.executable, "-c", "print('from before')" + _PRINTS, "1", str(tmp_path / "done")]
    ran = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=True)
    assert ran.stdout.splitlines() == ["from before", "line 0"]


def test_a_pipe_that_is_read_gets_every_line(tmp_path: Path) -> None:
    argv = [sys.executable, "-c", _PRINTS, "100", str(tmp_path / "done")]
    ran = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=True)
    assert ran.stdout.splitlines() == [f"line {i}" for i in range(100)]
    assert ran.stderr.count("ERROR:root:error") == 100


def test_the_other_users_of_the_pipe_still_wait_for_the_reader(tmp_path: Path) -> None:
    """The caller of the process shares its pipe, and may not expect a write to be refused."""
    read, write = os.pipe()
    subprocess.run(
        [sys.executable, "-c", _PRINTS, "1", str(tmp_path / "done")], stdout=write, check=True
    )
    assert os.get_blocking(write)
    os.close(write)
    os.close(read)


def test_a_file_is_appended_to_as_before(tmp_path: Path) -> None:
    log = tmp_path / "log"
    log.write_text("before\n")
    with log.open("ab") as out:
        argv = [sys.executable, "-c", _PRINTS, "3", str(tmp_path / "done")]
        subprocess.run(argv, stdout=out, timeout=60, check=True)
    assert log.read_text() == "before\nline 0\nline 1\nline 2\n"


_STARTS_A_CHILD = """
import subprocess, sys
from openral_core.unread_output import blocking_output, never_block_on_output
never_block_on_output()
child = "[print('x' * 1000) for _ in range(500)]"
with blocking_output() as out:
    code = subprocess.run([sys.executable, "-c", child], **out).returncode
sys.exit(code)
"""


def test_a_child_of_such_a_process_waits_for_a_slow_reader() -> None:
    """It prints more than the pipe holds before anybody reads: no line is lost."""
    argv = [sys.executable, "-c", _STARTS_A_CHILD]
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(1.5)
    out, err = process.communicate(timeout=60)
    assert (process.returncode, out.count(b"\n")) == (0, 500), err
