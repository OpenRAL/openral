"""An output that nobody reads must not hold up a process that can stop the robot."""

from __future__ import annotations

import contextlib
import io
import os
import stat
import sys
from collections.abc import Iterator
from typing import Any

__all__ = ["blocking_output", "never_block_on_output"]


class _LossyOutput(io.FileIO):
    """A descriptor whose writes neither raise nor block: what does not fit is lost."""

    def write(self, data: Any, /) -> int:  # noqa: ANN401  # reason: any buffer, as FileIO takes
        """Write ``data`` if that is possible; always reports it as written."""
        written = None
        with contextlib.suppress(OSError):
            written = super().write(data)
        return len(data) if written is None else written


def never_block_on_output() -> None:
    """Lose what this process prints rather than wait for somebody to read it.

    For a process that can stop motors. Its output is normally a pipe that ``ros2 launch``
    reads. A launch that hangs (Ctrl+S in its terminal, a stalled ssh session) stops reading,
    and after 64 KB every log line of every kind blocks, also the one just before the stop.

    Pipes and terminals get a non-blocking descriptor of their own, so nobody who shares them
    is affected, except a child process started later. A regular file never blocks and stays as
    it is. ``print``, ``logging``, structlog and ROS's console log then drop a line that does
    not fit; what goes to ``/rosout``, OTLP and the ROS log files is not affected. A terminal
    of another user (``sudo -u``) cannot be opened again and still blocks. A socket (a service
    that ``systemd`` starts) cannot either: it stops blocking for everybody who shares it, and
    they can lose lines too. A motor that does not stop would be worse.

    Example:
        >>> never_block_on_output()  # doctest: +SKIP
    """
    for fd, name in ((1, "stdout"), (2, "stderr")):
        try:
            mode = os.fstat(fd).st_mode
        except OSError:  # closed
            continue
        if not (stat.S_ISFIFO(mode) or stat.S_ISCHR(mode) or stat.S_ISSOCK(mode)):
            continue
        try:  # Linux: opens the same pipe or terminal again
            own = os.open(f"/proc/self/fd/{fd}", os.O_WRONLY | os.O_NONBLOCK | os.O_NOCTTY)
            os.dup2(own, fd)
            os.close(own)
        except OSError:  # a socket, a pipe without a reader, another system
            if not stat.S_ISCHR(mode):  # a terminal is shared with the shell
                os.set_blocking(fd, False)
        stream = getattr(sys, name)
        if stream is not None and not os.get_blocking(fd):  # not before: it could block here
            with contextlib.suppress(OSError, ValueError):
                stream.flush()
        lossy = io.BufferedWriter(_LossyOutput(fd, "w", closefd=False))
        text = io.TextIOWrapper(lossy, "utf-8", "backslashreplace", line_buffering=True)
        setattr(sys, name, text)


@contextlib.contextmanager
def blocking_output() -> Iterator[dict[str, int]]:
    """This process's output for a child that is no stop source: ``Popen(argv, **out)``.

    A child inherits what ``never_block_on_output`` did: it would lose what it prints faster
    than somebody reads, a traceback for example, or fail on it, as its language has it. It
    gets a descriptor that waits for the reader instead. Empty where the output blocks as usual.

    Example:
        >>> with blocking_output() as out:
        ...     subprocess.Popen(argv, **out)  # doctest: +SKIP
    """
    own: dict[str, int] = {}
    try:
        for fd, name in ((1, "stdout"), (2, "stderr")):
            with contextlib.suppress(OSError):  # closed, a socket, or nobody can read it
                if not os.get_blocking(fd):
                    flags = os.O_WRONLY | os.O_NONBLOCK | os.O_NOCTTY  # the opening never waits
                    own[name] = os.open(f"/proc/self/fd/{fd}", flags)
                    os.set_blocking(own[name], True)
        yield own
    finally:
        for fd in own.values():
            os.close(fd)
