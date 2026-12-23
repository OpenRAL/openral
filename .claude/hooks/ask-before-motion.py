#!/usr/bin/env python3
"""Claude Code PreToolUse hook: ask a person before a command that actuates a real robot.

"Actuates" means that motors are energised or moved. Dry runs, read-only checks, the e-stop
and commands to a graph that runs in simulation on this host pass without a prompt. A
command that cannot be parsed, or a hook that fails, asks. It reads the command's text, so
it does not see what a script does inside; the safety kernel is what protects people.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from pathlib import PurePosixPath

# Programs that only handle text: naming a robot command in their arguments runs nothing.
TEXT_ONLY = {"awk", "cat", "echo", "gh", "git", "grep", "head", "less", "ls", "printf", "rg"}
TEXT_ONLY |= {"sed", "tail", "tee", "wc"}
# Programs that run a command given to them as one quoted argument.
SHELLS = {"bash", "docker", "eval", "sh", "ssh", "su", "tmux", "zsh"}
# HIL modules that never energise or move a motor (see each module's docstring).
READ_ONLY_HIL = {
    "detect_jetson_live",
    "openarm_bringup_agreement",
    "openarm_can_live",
    "openarm_deploy",
    "openarm_ros_transport",
}
MOTION_SCRIPTS = {"openarm_world_voxel_run.sh", "real_bringup.launch.py"}
SUSPECT = re.compile(r"deploy\s+run|openral\s+(jog|prompt|estop|connect)|\bhil|hal_mode:=real")
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n.*?^\s*\2\s*$", re.DOTALL | re.MULTILINE)
SIM_GRAPH = re.compile(
    r"^\S*(python|ros2)\S* .*\bdeploy_e2e\.launch\.py .*\bhal_mode:=sim(\s|$)", re.MULTILINE
)
SEPARATORS = set(";&|()\n")


def _segments(command: str) -> list[list[str]]:
    """Split a shell command into simple commands, each a list of unquoted words."""
    lexer = shlex.shlex(command.replace("\\\n", " "), posix=True, punctuation_chars=";&|()\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    segments: list[list[str]] = [[]]
    for word in lexer:
        if word and set(word) <= SEPARATORS:
            segments.append([])
        else:
            segments[-1].append(word)
    return [segment for segment in segments if segment]


def _sim_graph_only() -> bool:
    """Tell whether this host runs a simulated graph and no real one."""
    processes = subprocess.run(
        ["ps", "-axww", "-o", "args="], capture_output=True, text=True, timeout=5, check=True
    ).stdout
    return bool(SIM_GRAPH.search(processes)) and "hal_mode:=real" not in processes


def _openral(args: list[str]) -> str | None:
    """Return why `openral <args>` actuates a robot, or None."""
    if "--help" in args or "-h" in args:
        return None
    if args[:2] == ["deploy", "run"]:
        return None if "--dry-run" in args else "`openral deploy run` starts the real robot"
    if args[:1] == ["connect"]:
        return "`openral connect` energises the arm's servos"
    live = {
        ("jog", "start"): "clears a latched stop",
        ("jog", "step"): "moves a joint",
        ("jog", "stop"): "lets the policy run again",
        ("estop", "reset"): "clears a latched stop, so the policy can run again",
    }
    why = live.get((args[0], args[1])) if len(args) > 1 else None
    if args[:1] == ["prompt"]:
        why = "gives the robot a goal to act on"
    if why is None or _sim_graph_only():
        return None
    return f"`openral {args[0]}` {why}"


def _hil(names: list[str]) -> str | None:
    """Return why running these HIL modules actuates a robot, or None."""
    moving = [name for name in names if name not in READ_ONLY_HIL]
    return f"HIL test {', '.join(moving)} energises or moves a robot" if moving else None


def _just(args: list[str]) -> str | None:
    """Return why `just <args>` actuates a robot, or None."""
    if "--dry-run" in args or "-n" in args or "--show" in args:
        return None
    if "hil" in args:
        robot = args[args.index("hil") + 1 :][:1]
        return _hil([robot[0].removeprefix("robot=")]) if robot else None
    return _hil(["so101_serial_live"]) if "hil-so101" in args else None


def _pytest(args: list[str]) -> str | None:
    """Return why `pytest <args>` actuates a robot, or None."""
    if "--collect-only" in args or "--co" in args or "--help" in args or "--version" in args:
        return None
    paths = [a.split("::")[0].rstrip("/") for a in args if not a.startswith("-")]
    paths = [p for p in paths if p in {".", "tests"} or "/" in p or p.endswith(".py")]
    everything = not paths or any(PurePosixPath(p).name in {"", "tests", "hil"} for p in paths)
    if everything:
        return "this pytest run includes `tests/hil/`, which moves any robot it can reach"
    modules = [PurePosixPath(p) for p in paths if PurePosixPath(p).parent.name == "hil"]
    return _hil([m.stem.removeprefix("test_") for m in modules])


def _ros2(args: list[str]) -> str | None:
    """Return why `ros2 <args>` actuates a robot, or None."""
    verb = tuple(args[:2])
    commands = {("topic", "pub"), ("action", "send_goal"), ("service", "call")}
    if verb not in commands and args[:1] != ["control"]:
        return None
    if verb[1:] and verb[1].startswith("list"):
        return None
    if any(word.endswith("/estop") for word in args) or _sim_graph_only():
        return None  # stopping a robot must never wait for a prompt
    return f"`ros2 {' '.join(verb)}` can command a running robot"


PROGRAMS = {
    "just": _just,
    "openral": _openral,
    "py.test": _pytest,
    "pytest": _pytest,
    "ros2": _ros2,
}


def why_it_actuates(command: str) -> str | None:
    """Return why `command` actuates a real robot, or None when it does not.

    Example:
        >>> why_it_actuates("openral deploy run --config bench.yaml")
        '`openral deploy run` starts the real robot'
        >>> why_it_actuates("openral deploy run --config bench.yaml --dry-run") is None
        True
    """
    try:
        segments = _segments(HEREDOC.sub(r"\3\n", command))
    except ValueError:
        return (
            "it could not be parsed and names a robot command" if SUSPECT.search(command) else None
        )
    for words in segments:
        names = [PurePosixPath(word).name for word in words]
        program = next((n for w, n in zip(words, names, strict=True) if "=" not in w), "")
        if program in TEXT_ONLY:
            continue
        if "hal_mode:=real" in words or MOTION_SCRIPTS & set(names):
            return "it brings up a real robot"
        for i, name in enumerate(names):
            why = PROGRAMS[name](words[i + 1 :]) if name in PROGRAMS else None
            if why:
                return why
        if SHELLS & set(names):
            for word in words:
                why = why_it_actuates(word) if " " in word and word != command else None
                if why:
                    return why
    return None


def main() -> None:
    """Read the tool call on stdin and print an `ask` decision when it actuates a robot."""
    try:
        why = why_it_actuates(json.load(sys.stdin)["tool_input"]["command"])
    except Exception as exc:  # a crash here would let the command through
        why = f"the check for robot motion failed ({exc!r})"
    if why:
        decision = {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": f"Real robot: {why}. Is the cell clear and attended?",
        }
        print(json.dumps({"hookSpecificOutput": decision}))


if __name__ == "__main__":
    main()
