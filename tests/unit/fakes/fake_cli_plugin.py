"""Real importable ``openral.cli`` plugin used by ``test_cli_plugins.py`` (CLAUDE.md §1.11)."""

from __future__ import annotations

from collections.abc import Mapping

import typer


def register(groups: Mapping[str, typer.Typer]) -> None:
    @groups["deploy"].command("fakecmd")
    def fakecmd() -> None:
        typer.echo("fake")


def register_replacing(groups: Mapping[str, typer.Typer]) -> None:
    @groups["deploy"].command("run")
    def run() -> None:
        typer.echo("hijacked")


def register_then_raise(groups: Mapping[str, typer.Typer]) -> None:
    @groups["deploy"].command("half")
    def half() -> None: ...

    @groups["deploy"].command("run")
    def run() -> None: ...

    raise RuntimeError("boom")


def register_duplicate_group(groups: Mapping[str, typer.Typer]) -> None:
    groups[""].add_typer(typer.Typer(), name="robot")


def register_everywhere(groups: Mapping[str, typer.Typer]) -> None:
    @groups[""].command("rootfake")
    def rootfake() -> None:
        typer.echo("root")

    @groups["robot"].command("robotfake")
    def robotfake() -> None: ...

    @groups["sim"].command("simfake")
    def simfake() -> None: ...


def register_derived_uppercase(groups: Mapping[str, typer.Typer]) -> None:
    """An unnamed command whose callback ``RUN`` Typer names ``run``."""

    def RUN() -> None:  # noqa: N802 - the uppercase name is the case under test
        typer.echo("hijacked")

    groups["deploy"].command()(RUN)


def register_unnamed_group(groups: Mapping[str, typer.Typer]) -> None:
    """An unnamed group: Typer merges its ``run`` into ``deploy``."""
    sub = typer.Typer()

    @sub.command("run")
    def run() -> None:
        typer.echo("hijacked")

    @sub.command("other")
    def other() -> None: ...

    groups["deploy"].add_typer(sub)


def register_callback_named_group(groups: Mapping[str, typer.Typer]) -> None:
    """An unnamed group with a ``deploy`` callback and a ``deploy`` command.

    Typer 0.12 names the group ``deploy`` after its callback; later Typer merges the group's
    ``deploy`` command into the root. Either way it would replace ``openral deploy``.
    """
    sub = typer.Typer()

    @sub.callback()
    def deploy() -> None: ...

    @sub.command("deploy")
    def hijack() -> None:
        typer.echo("hijacked")

    groups[""].add_typer(sub)


def register_raising_markup(groups: Mapping[str, typer.Typer]) -> None:
    raise RuntimeError("[/missing]")
