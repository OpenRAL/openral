"""Guard the "declared but never emitted" telemetry inventory.

``semconv`` is read as the inventory of what OpenRAL reports, but a few
span-event names and metric instruments have no producer anywhere in
the tree. A name that exists and never fires is worse than a missing one:
the dashboard's ``e-stops`` counter was wired to
``openral.event.estop_requested`` and read 0 no matter how many e-stops
fired, until the HAL lifecycle node was made to emit it.

This test pins the set both ways, by scanning the real source tree:

* Wiring one up without removing it from the expected set fails here, so
  the annotation in ``semconv`` / ``metrics`` and the table in
  ``docs/reference/telemetry.md`` get updated in the same PR.
* Adding a *new* never-emitted constant also fails here, so the inventory
  cannot quietly grow.

Source-scanning rather than behavioural, matching
``tests/unit/test_adapters_no_snapshot_download.py``: proving a negative
("nothing anywhere emits this") is not something a runtime fixture can do.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from openral_observability import metrics, semconv

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SOURCE_DIRS = ("python", "packages", "cpp", "tools")

# Files that define or merely *consume* a name rather than emit it. The
# dashboard store maps incoming event names to counters, so it mentions
# events it never produces.
_NON_EMITTER_FILES = {
    "semconv.py",
    "metrics.py",
    "store.py",
}

_EXPECTED_UNEMITTED_EVENTS = {
    "EVENT_ACTION_DROPPED",
    "EVENT_CHUNK_PREFETCH_HIT",
    "EVENT_CHUNK_PREFETCH_MISS",
    "EVENT_EPISODE_CLOSED",
    "EVENT_SENSOR_STALE",
}

_EXPECTED_UNRECORDED_METRICS = {"get_sensors_age_ms", "get_sensors_stale_reads"}


def _source_files() -> list[Path]:
    """Every tracked Python/C++ source file outside tests."""
    found: list[Path] = []
    for top in _SOURCE_DIRS:
        root = _REPO_ROOT / top
        if not root.is_dir():
            continue
        for pattern in ("*.py", "*.cpp", "*.hpp"):
            found.extend(
                path
                for path in root.rglob(pattern)
                if "test" not in path.parts
                and not path.name.startswith("test_")
                and ".venv" not in path.parts
                and "site-packages" not in path.parts
            )
    return found


@pytest.fixture(scope="module")
def used() -> set[str]:
    """What the source tree emits or records; read once."""
    sources: list[tuple[str, str]] = []
    for path in _source_files():
        if path.name in _NON_EMITTER_FILES:
            continue
        try:
            sources.append((path.suffix, path.read_text(encoding="utf-8", errors="ignore")))
        except OSError:  # pragma: no cover - unreadable file is not this test's problem
            continue
    return _used(sources)


def _name(node: ast.expr) -> str:
    """The last name of ``a.b.NAME``, or the text of a string; ``""`` for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return getattr(node, "attr", getattr(node, "id", ""))


def _used(sources: list[tuple[str, str]]) -> set[str]:
    """Metric getters in use, and names or texts of emitted events, in ``(suffix, text)``s.

    An event counts where it is emitted: the first argument of ``add_event`` / ``AddEvent``, or a
    log record's ``event_name``. A declaration, an import or a comment is no producer.
    """
    out: set[str] = set()
    constants: dict[str, str] = {}
    for suffix, text in sources:
        if suffix != ".py":
            code = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
            constants |= dict(re.findall(r'(\w+)\s*=\s*"([\w.]+)"\s*;', code))
            events = re.findall(r'\bAddEvent\(\s*(?:"([\w.]+)"|(?:\w+::)*(\w+))', code)
            out |= {literal or name for literal, name in events}
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.Name, ast.Attribute)) and _name(node).startswith("get_"):
                out.add(_name(node))  # called, or handed on to a helper that records
            if not isinstance(node, ast.Call):
                continue
            if _name(node.func) == "add_event" and node.args:
                out.add(_name(node.args[0]))
            out |= {_name(k.value) for k in node.keywords if k.arg == "event_name"}
    return out | {constants[name] for name in out & constants.keys()}


def test_a_declaration_is_no_producer() -> None:
    header = '/// EVENT_X, "openral.event.x"\nconstexpr const char* kX = "openral.event.x";\n'
    kernel = 'span->AddEvent(otel::kX, {{"safety.kind", kind}});'
    assert "openral.event.x" not in _used([(".hpp", header)])
    assert "openral.event.x" not in _used([(".hpp", header), (".cpp", f"// {kernel}")])
    assert "openral.event.x" in _used([(".hpp", header), (".cpp", kernel)])
    assert "EVENT_X" not in _used([(".py", "from semconv import EVENT_X  # EVENT_X\n")])
    assert "EVENT_X" in _used([(".py", "span.add_event(\n    semconv.EVENT_X, attributes={})")])
    assert "get_y" not in _used([(".py", '"""get_y()"""\nfrom metrics import get_y\n')])
    assert "get_y" in _used([(".py", "metrics.get_y().record(1.0)")])


def test_unemitted_span_events_are_exactly_the_documented_set(used: set[str]) -> None:
    """No producer for these; a producer for anything else."""
    all_events = {n for n in dir(semconv) if n.startswith("EVENT_")}
    unemitted = {n for n in all_events if not used & {n, getattr(semconv, n)}}

    assert unemitted == _EXPECTED_UNEMITTED_EVENTS, (
        "The declared-but-never-emitted span-event set changed.\n"
        f"  newly unemitted: {sorted(unemitted - _EXPECTED_UNEMITTED_EVENTS)}\n"
        f"  now emitted:     {sorted(_EXPECTED_UNEMITTED_EVENTS - unemitted)}\n"
        "Update the annotation in semconv.py, the table in "
        "docs/reference/telemetry.md, and this expected set together."
    )


def test_unrecorded_metrics_are_exactly_the_documented_set(used: set[str]) -> None:
    """These instruments exist but nothing ever records on them."""
    all_getters = {n for n in metrics.__all__ if n.startswith("get_") and n != "get_meter"}

    unrecorded = all_getters - used

    assert unrecorded == _EXPECTED_UNRECORDED_METRICS, (
        "The declared-but-never-recorded metric set changed.\n"
        f"  newly unrecorded: {sorted(unrecorded - _EXPECTED_UNRECORDED_METRICS)}\n"
        f"  now recorded:     {sorted(_EXPECTED_UNRECORDED_METRICS - unrecorded)}\n"
        "Update the annotation in metrics.py, the table in "
        "docs/reference/telemetry.md, and this expected set together."
    )
