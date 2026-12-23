#!/usr/bin/env python3
"""Claude Code PreToolUse hook: ask a person before a command that actuates a real robot.

"Actuates" means that motors are energised or moved. A command that mentions a robot command
asks unless this file can tell that it is harmless: a dry run or `--help`, a text tool such
as `grep`, a read-only HIL test, the e-stop, or a live command that can only reach a simulated
graph on this host. It reads the command's text, so it does not see what a script does
inside; the safety kernel is what protects people.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

# Commands that bring up or energise real hardware.
REAL = re.compile(
    r"\bdeploy\s+run\b|\bopenral\S*\s+connect\b|\bconnect\s+--robot\b"
    r"|\bhal_mode:=real\b|\breal_bringup\b|\bopenarm_world_voxel_run\b"
)
# Commands to a running graph. Stopping a robot must never wait for a prompt.
LIVE = re.compile(
    r"\bjog\s+(start|step|stop)\b|\bestop\s+reset\b|\bopenral\S*\s+prompt\b"
    r"|\bros2\s+topic\s+pub\b(?![^;&|\n]*\s/openral/estop\s)"
    r"|\bros2\s+(action\s+send_goal|service\s+call|(lifecycle|param)\s+set|control\s+(?!list))"
)
# The command may reach another host or ROS graph than this process would.
ELSEWHERE = re.compile(r"\b(ssh|docker|ROS_\w+|RMW_\w+|CYCLONEDDS_\w+|FAST\w+)\b|--robot\b")
# Settings that let ROS reach other hosts whatever the discovery range says.
# A stricter form of `openral_core.ros_graph_scope`, which needs the workspace to import.
PEERS = {"ROS_STATIC_PEERS", "ROS_DISCOVERY_SERVER", "CYCLONEDDS_URI"}
PEERS |= {"FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE"}
SIM_GRAPH = re.compile(
    r"^\S*(python|ros2)\S* .*\bdeploy_e2e\.launch\.py .*\bhal_mode:=sim(\s|$)", re.MULTILINE
)
REAL_GRAPH = re.compile(
    r"hal_mode:=real|real_bringup|ros2_control_node|_robot_driver|xsarm|franka_ros2"
)

# Programs that only handle text: naming a robot command in their arguments runs nothing.
# Not `sed`: its `e` command runs a shell.
TEXT_ONLY = {"cat", "echo", "gh", "git", "grep", "head", "less", "ls", "printf", "rg"}
TEXT_ONLY |= {"tail", "tee", "wc"}
GIT_RUNS_A_COMMAND = {"-c", "bisect", "config", "filter-branch", "foreach", "rebase"}
# Programs that run a command given to them as an argument or on stdin.
SHELLS = {"bash", "docker", "eval", "sh", "ssh", "su", "tmux", "xargs", "zsh"}
# HIL modules that never energise or move a motor (see each module's docstring).
READ_ONLY_HIL = {
    "detect_jetson_live",
    "openarm_bringup_agreement",
    "openarm_can_live",
    "openarm_deploy",
    "openarm_ros_transport",
}
HEREDOC = re.compile(
    r"^([^\n]*)<<-?[ \t]*(['\"]?)(\w+)\2([^\n]*)\n(.*?)^[ \t]*\3[ \t]*$", re.DOTALL | re.MULTILINE
)
SEPARATORS = set(";&|()\n")
ESCAPED = re.compile(r"\\.", re.DOTALL)
# Text the shell takes literally: an escape, a single-quoted string or a comment.
LITERAL = re.compile(r"\\.|\$'(?:[^'\\]|\\.)*'|'[^']*'|(?<![^\s;&|()])#[^\n]*", re.DOTALL)
BACKTICKS = re.compile(r"`((?:[^`\\]|\\.)*)`?", re.DOTALL)


def _segments(command: str) -> list[list[str]]:
    """Split a shell command into simple commands, each a list of unquoted words."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""  # a comment would swallow the newline that ends it
    segments: list[list[str]] = [[]]
    for word in lexer:
        if word and set(word) <= SEPARATORS:
            segments.append([])
        else:
            segments[-1].append(word)
    return [segment for segment in segments if segment]


def _names(words: list[str]) -> list[str]:
    return [PurePosixPath(word).name for word in words]


def _closing_parenthesis(text: str, start: int) -> int:
    """Return the index of the `)` that closes a `$(` whose content begins at `start`."""
    depth, double, i = 0, False, start
    while i < len(text):
        skipped = (ESCAPED if double else LITERAL).match(text, i) or BACKTICKS.match(text, i)
        if skipped:
            i = skipped.end()
            continue
        if text.startswith("$(", i):
            i = _closing_parenthesis(text, i + 2) + 1
            continue
        if text[i] == '"':
            double = not double
        elif text[i] == "(" and not double:
            depth += 1
        elif text[i] == ")" and not double:
            words = re.findall(r"\b(case|esac)\b", text[start:i])
            if depth:
                depth -= 1
            elif words.count("case") <= words.count("esac"):  # else it ends a `case` pattern
                return i
        i += 1
    return len(text)


def _take_substitutions(text: str, *, quotes: bool = True) -> tuple[str, list[str]]:
    """Split `text` into the text without its `$(...)` and backtick pairs, and their contents.

    `quotes=False` reads `text` as a heredoc body, where quotes protect nothing.
    """
    rest, inner = "", []
    double, i = False, 0
    while i < len(text):
        literal = (LITERAL if quotes and not double else ESCAPED).match(text, i)
        backticks = BACKTICKS.match(text, i)
        if literal:
            rest += literal[0]
            i = literal.end()
        elif backticks:
            inner.append(re.sub(r"\\([`$\\])", r"\1", backticks[1]))
            i = backticks.end()
        elif text.startswith("$(", i):
            end = _closing_parenthesis(text, i + 2)
            inner.append(text[i + 2 : end])
            i = end + 1
        else:
            double ^= text[i] == '"'
            rest += text[i]
            i += 1
    return rest, inner


def _drop_text_heredocs(command: str) -> str:
    """Remove the heredoc bodies that no shell runs, but keep what an unquoted one expands."""

    def keep(match: re.Match[str]) -> str:
        opening = f"{match[1]} {match[4]}"
        if SHELLS & set(_names(re.findall(r"[^\s;&|()'\"]+", opening))):
            return f"{opening}\n{match[5]}"
        expanded = [] if match[2] else _take_substitutions(match[5], quotes=False)[1]
        return f"{opening}\n" + "\n".join(f"$({inner}\n)" for inner in expanded)

    return HEREDOC.sub(keep, command)


def stays_on_this_host(env: Mapping[str, str]) -> bool:
    """Tell whether a ROS command run under `env` reaches no robot on another host."""
    if env.get("CLAUDE_CODE_REMOTE") == "true":
        return True  # no robot is attached to a cloud container
    if env.get("RMW_IMPLEMENTATION") == "rmw_zenoh_cpp" or any(env.get(name) for name in PEERS):
        return False
    return (
        env.get("ROS_LOCALHOST_ONLY") == "1"
        or env.get("ROS_AUTOMATIC_DISCOVERY_RANGE") == "LOCALHOST"
    )


def only_simulation_runs(processes: str) -> bool:
    """Tell whether `processes`, one command line each, hold a simulated graph and no real one."""
    return bool(SIM_GRAPH.search(processes)) and not REAL_GRAPH.search(processes)


def only_commands_a_running_graph(command: str, cwd: Path) -> bool:
    """Tell whether all that `command` can move is the graph this process would reach."""
    return not ELSEWHERE.search(command) and why_it_actuates(command, cwd, live=False) is None


def _processes() -> str:
    """Return the command line of every process on this host."""
    return subprocess.run(
        ["ps", "-axww", "-o", "args="], capture_output=True, text=True, timeout=5, check=True
    ).stdout


def _hil(modules: list[str]) -> str | None:
    """Return why running these HIL modules actuates a robot, or None."""
    moving = [module for module in modules if module not in READ_ONLY_HIL]
    return f"HIL test {', '.join(moving)} energises or moves a robot" if moving else None


def _broad_run() -> str | None:
    """Return why a run that also collects `tests/hil/` can actuate a robot, or None."""
    if os.environ.get("CLAUDE_CODE_REMOTE") == "true":
        return None  # no robot is attached to a cloud container
    return "this run includes `tests/hil/`, which moves any robot it can reach"


def _just(args: list[str]) -> str | None:
    """Return why `just <args>` actuates a robot, or None."""
    if {"--dry-run", "-n", "--show", "-s", "--list", "-l"} & set(args):
        return None
    modules = ["so101_serial_live"] if "hil-so101" in args else []
    modules += [
        b.split("=")[-1] for i, a in enumerate(args) if a == "hil" for b in args[i + 1 : i + 2]
    ]
    return _hil(modules) or (_broad_run() if {"test-k", "test-changed-run"} & set(args) else None)


def _pytest(args: list[str], cwd: Path) -> str | None:
    """Return why `pytest <args>` in `cwd` actuates a robot, or None."""
    if {"--collect-only", "--co", "--help", "-h", "--version"} & set(args):
        return None
    broad = False
    ignored: list[Path] = []
    previous = ""
    modules: list[str] = []
    paths: list[Path] = []
    for arg in args:
        option, previous = previous, arg
        if arg.startswith("--ignore=") or option == "--ignore":
            ignored.append((cwd / arg.split("=")[-1]).resolve())
            continue
        name = arg.split("::")[0]
        if "{" in name or "$" in name:
            return "the test paths of this pytest run cannot be read"
        if arg.startswith("-") or not name:
            continue
        found = [Path(match) for match in glob.glob(str(cwd / name))]
        if "hil" in PurePosixPath(name).parent.parts and not found:
            modules.append(PurePosixPath(name).stem)
        elif name.endswith(".py") and not found:
            paths.append(cwd / name)  # a missing file selects nothing, not the whole tree
        paths += found
    for path in (p.resolve() for p in paths or ([] if modules else [cwd])):
        if path.parent.name == "hil" and path.is_file():
            modules.append(path.stem)
        elif path.name == "hil" and path.parent.name == "tests":
            return "this run includes `tests/hil/`, which moves any robot it can reach"
        for hil in (path / "tests" / "hil", path / "hil"):
            broad = broad or ((hil / "conftest.py").is_file() and hil not in ignored)
    if broad and _broad_run():
        return _broad_run()
    return _hil([module[5:] if module.startswith("test_") else module for module in modules])


def _segment(words: list[str], cwd: Path, *, feeds_a_shell: bool, live: bool) -> str | None:
    """Return why one simple command actuates a robot, or None."""
    names = _names(words)
    shell = bool(SHELLS & set(names))
    for word in words:
        why = why_it_actuates(word, cwd, live=live) if shell and re.search(r"\s", word) else None
        if why:
            return why
    program = next((n for i, n in enumerate(names) if "=" not in words[i]), "")
    text_only = program in TEXT_ONLY and not feeds_a_shell
    for word in words:  # `git -c alias.x='!command'` and `gh alias set x '!command'`
        alias = re.match(r"(?:[\w.-]+=)?!(.*)", word, re.DOTALL)
        why = why_it_actuates(alias[1], cwd, live=live) if text_only and alias else None
        if why:
            return why
    if program == "git" and GIT_RUNS_A_COMMAND & set(words):
        text_only = False
    if any(word.startswith("#") for word in words):
        text_only = False  # a comment can hold the quote that hides the next line
    if text_only or {"--help", "-h"} & set(words):
        return None
    for i, name in enumerate(names):
        args = words[i + 1 :]
        why = _just(args) if name == "just" else None
        if name in {"pytest", "py.test"}:
            why = _pytest(args, cwd)
        if why:
            return why
    text = " ".join(w for w in words if not (shell and re.search(r"\s", w))) + " "
    real = REAL.search(text)
    if real and not (real[0].startswith("deploy") and "--dry-run" in words):
        return f"`{real[0]}` starts or energises a real robot"
    moves = LIVE.search(text) if live else None
    return f"`{moves[0].strip()}` can move a running robot" if moves else None


def why_it_actuates(command: str, cwd: Path, *, live: bool = True) -> str | None:
    """Return why `command`, run in `cwd`, actuates a real robot, or None when it does not.

    `live=False` leaves out the commands that act on a graph that is already running.

    Example:
        >>> why_it_actuates("openral deploy run --config bench.yaml", Path())
        '`deploy run` starts or energises a real robot'
        >>> why_it_actuates("openral deploy run --config bench.yaml --dry-run", Path()) is None
        True
    """
    command = command.replace("\\\n", " ")
    command = _drop_text_heredocs(command)
    command, substitutions = _take_substitutions(command)
    for inner in substitutions:
        why = why_it_actuates(inner, cwd, live=live)
        if why:
            return why
    try:
        segments = _segments(command)
    except ValueError:
        named = REAL.search(command) or LIVE.search(command + " ") or re.search(r"\bhil\b", command)
        return "it names a robot command and could not be parsed" if named else None
    # `echo "deploy run ..." | bash`, and the same into the bare `openral` prompt.
    feeds_a_shell = any(
        SHELLS & set(names) or names[-1] == "openral" for names in map(_names, segments)
    )
    for words in segments:
        if words[0] == "cd" and len(words) > 1:
            cwd = cwd / Path(words[1]).expanduser()
        why = _segment(words, cwd, feeds_a_shell=feeds_a_shell, live=live)
        if why:
            return why
    return None


def decide(command: str, cwd: Path) -> str | None:
    """Return why a person must approve `command`, or None when it can run."""
    why = why_it_actuates(command, cwd)
    if why is None or not only_commands_a_running_graph(command, cwd):
        return why
    return None if stays_on_this_host(os.environ) and only_simulation_runs(_processes()) else why


def main() -> None:
    """Read the tool call on stdin and print an `ask` decision when it actuates a robot."""
    try:
        call = json.load(sys.stdin)
        why = decide(call["tool_input"]["command"], Path(call.get("cwd") or "."))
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
