"""Whether a real deploy may act on its start prompt, or must wait for a person.

``openral deploy run --initial-task "…"`` hands the reasoner an operator's instruction. The
same command line also runs when nobody is there: a supervisor relaunches it after a crash,
or the computer comes back after a power cut. ``StartRecord`` is the one-word file both
sides share: the CLI writes it around the launch, the reasoner in between.

======== ==========================================================================
Word     Meaning
======== ==========================================================================
go       A person started this run after a clean one: one start prompt may move it.
wait     Anything else, a stop since then included: the start prompt waits for an operator.
running  The ``go`` was used: a restarted node that sends the prompt again waits.
ended    The reasoner ended normally, with proof that nothing ran and nothing was stopped.
clear    A person (Ctrl+C) ended the run, and it did (the only word that allows a ``go``).
======== ==========================================================================

A missing, unreadable or unknown word counts as ``running``: when it is not known how the
last run ended, the robot waits. The safety kernel keeps a record of its own and starts latched
unless its last run ended clean and not stopped; that voids the ``go`` too
(``kernel_ended_stopped``).
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import stat
import time
from pathlib import Path
from urllib.parse import quote

__all__ = [
    "StartRecord",
    "UnplannedEndRecord",
    "end_unplanned",
    "kernel_ended_stopped",
    "other_stop_records",
    "start_record_path",
    "started_by_a_person",
    "stop_record_path",
    "unplanned_ends",
]

# The safety kernel's own stop record (``record_for`` in ``stop_record.cpp``), byte for byte, when
# its last run ended cleanly and unlatched. Anything else counts as stopped, there and here.
_KERNEL_CLEAR = f"{'openral-stop-record 1 clear':<62} c".encode()

_UNPLANNED = ".unplanned"
_KILLED = "was killed, or the computer went down"
_MAX_NOTE = 199  # what the safety kernel reads of a note (``note_exists``), less the line's end


def start_record_path(robot: str, serial: str | None) -> Path:
    """The record of this unit: ``$XDG_STATE_HOME/openral/deploy/<robot>[@<serial>].start``.

    Every other character than letters, digits and ``_.-~`` is percent-encoded, so ``@`` stands
    in neither part: two units never share a file.

    Example:
        >>> start_record_path("so100_follower", "A1").name
        'so100_follower@A1.start'
    """
    state = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    unit = "@".join(quote(part, safe="") for part in (robot, serial) if part)
    return Path(state) / "openral" / "deploy" / f"{unit}.start"


def kernel_ended_stopped(robot: str, serial: str | None) -> bool:
    """Whether this unit's next safety kernel starts latched, by the stop record it keeps.

    The reasoner may come up after that latch was reset, so the go is decided here, before the
    launch. No record counts as stopped, as it does for the kernel: a first start, or a lost
    file. It is ``$XDG_STATE_HOME/openral/safety/<robot>[@<serial>].stop``, by the manifest's
    name (``stop_record_file`` in ``deploy_e2e.launch.py``). A stop under this robot's other
    name counts too (``other_stop_records``), and so does a deploy that did not end as a person
    asked (``unplanned_ends``).
    """
    others = other_stop_records(robot, serial)
    return (
        not _says_clear(stop_record_path(robot, serial))
        or not all(_says_clear(record) for record in others.parent.glob(others.name))
        or bool(unplanned_ends(robot, serial))
    )


def stop_record_path(robot: str, serial: str | None) -> Path:
    """The safety kernel's stop record: ``$XDG_STATE_HOME/openral/safety/<robot>[@<serial>].stop``.

    Example:
        >>> stop_record_path("so101_follower", None).name
        'so101_follower.stop'
    """
    path = start_record_path(robot, serial)
    return path.parent.parent / "safety" / f"{path.stem}.stop"


def other_stop_records(robot: str, serial: str | None) -> Path:
    """This unit's stop records under its other name; a ``*`` in the file name stands for any text.

    The same arm may be started once with its serial and once without, which makes two records. So
    a start without a serial also looks at every record of this model with one, and a start with a
    serial at the record without. One that does not say clear starts the kernel stopped, whichever
    is newer: clocks are set back. A reset deletes it (``other_stop_records`` of the kernel), and
    under that name the next start is a first one, stopped too. Two units with different serials
    never count for each other.

    Example:
        >>> other_stop_records("so101", "A1").name, other_stop_records("so101", None).name
        ('so101.stop', 'so101@*.stop')
    """
    own = stop_record_path(robot, None)
    return own if serial else own.with_name(f"{own.stem}@*.stop")


def unplanned_ends(robot: str, serial: str | None) -> list[Path]:
    """What this unit's deploys left behind that did not end as a person asked, oldest first.

    Under its other name too, as for ``other_stop_records``. The safety kernel gets the list
    (``unplanned_end_records``), starts stopped for it, and its reset deletes them.

    Example:
        >>> unplanned_ends("no_such_robot", None)
        []
    """
    own = stop_record_path(robot, serial)
    found = {
        note
        for stop_record in (own.name, other_stop_records(robot, serial).name)
        for note in own.parent.glob(f"{stop_record}.*{_UNPLANNED}")
    }
    return sorted(found, key=lambda note: note.name.rpartition(".stop.")[2])


class UnplannedEndRecord:
    """A deploy's own note that it did not end as a person asked, kept while it runs.

    It is on disk from before the first node starts and is deleted only when a person ends the
    deploy (Ctrl+C). So whatever else ends it leaves the note: a part that crashed, an error of
    the launch, ``kill -9`` of the launch, SIGTERM, a lost ssh connection, a power cut. Each
    deploy writes a file of its own, ``<stop record>.<when>.unplanned``, and holds a lock on it,
    so that a reset deletes only those of deploys that are gone.

    Example:
        >>> import tempfile
        >>> os.environ["XDG_STATE_HOME"] = tempfile.mkdtemp()
        >>> crashed = UnplannedEndRecord("so101", "A1")
        >>> crashed.begin()
        >>> crashed.note("the skill runner exited -11")
        >>> crashed.ended_as_asked()  # Ctrl+C afterwards does not undo it
        >>> unplanned_ends("so101", "A1") == [crashed.path]
        True
    """

    def __init__(self, robot: str, serial: str | None, *, path: Path | str | None = None) -> None:
        """Nothing is written yet. ``path``: as chosen by ``openral deploy run``."""
        record = stop_record_path(robot, serial)
        self.path = Path(path or record.with_name(f"{record.name}.{time.time_ns()}{_UNPLANNED}"))
        self._fd = -1
        self._is_final = False

    def begin(self) -> None:
        """Before anything starts: from here on, no end is a planned one until it is said.

        Raises:
            OSError: The note cannot be kept; the robot must not be started.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        self._write(f"the one started {started} {_KILLED}")
        os.fsync(self._fd)
        _sync_folder(self.path.parent)

    def note(self, reason: str) -> None:
        """The deploy ends, or lost a part, for ``reason``. The first reason stays.

        Does not wait for the disk: the graph must end now. Only the reason can be lost by that,
        in a power cut.

        Raises:
            OSError: The reason is not written. The note itself still is.
        """
        if self._fd >= 0 and not self._is_final:
            self._is_final = True
            self._write(reason)

    def ended_as_asked(self) -> None:
        """A person ends the deploy (or see ``end_unplanned``), and nothing went wrong before.

        Raises:
            OSError: The note cannot be deleted; the next start is stopped for it.
        """
        if self._fd >= 0 and not self._is_final:
            self._is_final = True
            self.path.unlink(missing_ok=True)
            _sync_folder(self.path.parent)

    def _write(self, text: str) -> None:
        _write_note(self._fd, text)


def end_unplanned(note: Path, reason: str) -> None:
    """Keep another process's ``UnplannedEndRecord``: it is asked to end, but not by a person.

    ``ros2 launch`` gets the same signal for every end and would delete its note. Renamed, it
    stays, on a full disk too. A reason that is already in it stays as well. Does not wait for
    the disk.

    Raises:
        OSError: The note may be deleted. (A disk that is read-only does not let it be.)

    Example:
        >>> import tempfile
        >>> os.environ["XDG_STATE_HOME"] = tempfile.mkdtemp()
        >>> deploy = UnplannedEndRecord("so101", "A1")
        >>> deploy.begin()
        >>> end_unplanned(deploy.path, "the terminal was closed")
        >>> deploy.ended_as_asked()
        >>> [note.read_text().strip() for note in unplanned_ends("so101", "A1")]
        ['the terminal was closed']
    """
    record = note.name.removesuffix(_UNPLANNED).rpartition(".")[0]
    kept = note.with_name(f"{record}.{time.time_ns()}{_UNPLANNED}")
    with contextlib.suppress(FileNotFoundError):  # the launch has not come that far
        note.rename(kept)
    kept.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(kept, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        text = os.pread(fd, _MAX_NOTE + 1, 0).decode("ascii", "replace").strip()
        if not text or text.endswith(_KILLED):
            _write_note(fd, reason)
    finally:
        os.close(fd)


def _write_note(fd: int, text: str) -> None:
    line = " ".join(text.split()).encode("ascii", "replace")[:_MAX_NOTE] + b"\n"
    os.pwrite(fd, line, 0)
    os.ftruncate(fd, len(line))


def _sync_folder(path: Path) -> None:
    folder = os.open(path, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def _says_clear(record: Path) -> bool:
    def as_the_kernel(path: str, flags: int) -> int:
        return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    try:
        with open(record, "rb", opener=as_the_kernel) as file:
            is_file = stat.S_ISREG(os.fstat(file.fileno()).st_mode)
            return is_file and file.read(len(_KERNEL_CLEAR) + 1) == _KERNEL_CLEAR
    except OSError:
        return False


def started_by_a_person() -> bool:
    """Whether this process was typed at an interactive shell.

    A terminal alone proves little: ``docker compose`` with ``tty: true`` and a systemd unit
    with a ``TTYPath`` have one too. An interactive shell also gives each typed command a
    process group of its own, in the foreground, so the command is not in the group of the
    terminal's session leader. A supervised command is that leader or shares its group, and
    so does one started from a shell's start-up file (an automatic login after a power cut).
    """
    try:
        group = os.getpgrp()
        return os.isatty(0) and os.tcgetpgrp(0) == group and os.getsid(0) != group
    except OSError:
        return False


class StartRecord:
    """The start record at ``path``; see the module docstring for its words.

    Example:
        >>> import tempfile
        >>> path = Path(tempfile.mkdtemp()) / "robot.start"
        >>> StartRecord(path).begin(by_person=True)  # nothing says how the last run ended
        'the last run on this robot is not known to have ended cleanly'
        >>> StartRecord(path).take_go()
        False
        >>> cli = StartRecord(path)
        >>> cli.stopping()
        >>> StartRecord(path).ended()
        >>> cli.finish()
        >>> StartRecord(path).begin(by_person=True) is None
        True
        >>> StartRecord(path).take_go(), StartRecord(path).take_go()
        (True, False)
    """

    def __init__(self, path: Path | str) -> None:
        """Nothing is read or written yet."""
        self.path = Path(path)
        unit = hashlib.sha256(str(self.path.absolute()).encode()).hexdigest()[:16]
        self._void = Path("/dev/shm") / f"openral-{unit}.start-void"
        self._asked_to_end = False
        self._revoked = False

    def begin(self, *, by_person: bool, kernel_stopped: bool = False) -> str | None:
        """Before the launch: ``None`` for a go, else why the start prompt must wait.

        Raises:
            OSError: The record cannot be written; the start prompt must wait, and so must the
                next one (``is_stale`` says when that is not certain).
        """
        why = None
        if not by_person:
            why = "it was not typed at an interactive shell"
        elif self._read() != "clear":
            why = "the last run on this robot is not known to have ended cleanly"
        elif kernel_stopped:
            why = (
                "the safety kernel starts stopped: its last run is not known to have ended "
                "reset and clean"
            )
        self._write("wait" if why else "go")
        return why

    def take_go(self) -> bool:
        """Use up the go: ``True`` once per start, and only when that is on disk."""
        if self._revoked or self._read() != "go":
            return False
        try:
            self._write("running")
        except OSError:
            return False
        return True

    def revoke(self) -> None:
        """The robot was stopped: the go was given before that, so it no longer counts.

        On disk too, for a reasoner that restarts alone before the start prompt arrives.

        Raises:
            OSError: The record cannot be written; the go is void for this object only.
        """
        self._revoked = True
        if self._read() == "go":
            self._write("wait")

    def reopen(self) -> None:
        """A reasoner starts: an earlier one's ``ended`` says nothing about this one."""
        if self._read() == "ended":
            self._write("running")

    def ended(self) -> None:
        """The reasoner ends normally, and it is proven that the robot is not stopped."""
        if self._read() in ("go", "wait", "running"):
            self._write("ended")

    def stopping(self) -> None:
        """A person asks the run to end. A reasoner that ended before this did so on its own."""
        self._asked_to_end = self._asked_to_end or self._read() != "ended"

    def finish(self) -> None:
        """After the launch: ``clear`` when the run was asked to end and the reasoner did."""
        if self._asked_to_end and self._read() == "ended":
            self._write("clear")

    def is_stale(self) -> bool:
        """Whether an old word is still on a disk that takes no new one.

        Until the computer restarts, the next start asks all the same; after that it is believed.
        """
        return self._void.exists()

    def _read(self) -> str:
        if self.is_stale():
            return "running"
        try:
            return self.path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            return "running"

    def _write(self, word: str) -> None:
        """Replace the word atomically, and on disk before returning (a power cut).

        A word that cannot be replaced is deleted: an old ``clear`` or ``go`` must not outlive
        the run that could not write over it.
        """
        try:
            self._replace(word)
        except OSError:
            self._forget()
            raise
        with contextlib.suppress(OSError):
            self._void.unlink(missing_ok=True)

    def _forget(self) -> None:
        """Delete the record, on a full disk too; on a read-only one void it in memory."""
        try:
            self.path.unlink(missing_ok=True)
            _sync_folder(self.path.parent)
        except OSError:
            with contextlib.suppress(OSError):
                self._void.touch()

    def _replace(self, word: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(word + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(self.path)
        _sync_folder(self.path.parent)
