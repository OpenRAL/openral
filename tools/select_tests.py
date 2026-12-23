"""Selective test execution — choose the pytest targets a diff actually needs.

Maps a git diff to the minimal test set that can observe it: derive the
workspace dependency graph (each ``python/<pkg>/pyproject.toml``, plus the
imports of the ROS packages under ``packages/``), expand changed packages by
transitive dependents, then select per-package test dirs, any test file whose
``import openral_*`` set intersects the affected packages, and any test file
that names the changed path.

Every selection carries a reason (CLAUDE.md §1.4). A blast-radius change (root
config, lockfile, shared conftest, this tool's own inputs) forces a full run,
and so does a changed path that selects nothing and is not declared inert in
``ignore_globs``: no silent false negative.

Run::

    uv run python tools/select_tests.py --base origin/master --head HEAD
    uv run python tools/select_tests.py --files python/core/src/openral_core/schemas.py
    uv run python tools/select_tests.py --base origin/master --github-output  # CI

Example:
    >>> from pathlib import Path
    >>> cfg = load_config(Path(__file__).resolve().parent / "test_selection.toml")
    >>> "pyproject.toml" in cfg.full_run_globs
    True
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import tomllib
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent

# Source extensions that, when changed but unattributable to any package,
# always trigger a conservative full run, even if some test names the path.
_SOURCE_SUFFIXES = frozenset(
    {".py", ".pyi", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".h", ".c", ".pyx"}
)

# Matches `import openral_x` / `from openral_x import ...` (the import name,
# e.g. `openral_core`, not the distribution name `openral-core`).
_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+(openral_[a-z_]+)", re.MULTILINE)

# One path part inside a string literal: `cpp` in `"cpp" / "kernel"` or `"cpp/kernel"`.
_PATH_PART_RE = re.compile(r"(?<=[\"'/])[^\"'/\s]+(?=[\"'/])")

# Matches a distribution dep like `"openral-core"` in a pyproject dependency list.
_DEP_RE = re.compile(r"openral-[a-z-]+")


class CapabilityGap(BaseModel):
    """A capability the CI runner provably cannot provide (issue #163).

    A skip whose reason matches ``skip_patterns`` is *declared-not-run* — named
    and counted in the lane ledger — rather than a lane failure. Every other
    skip still fails the lane, so a real provisioning gap (``panda.srdf not
    installed``) can never hide behind a hardware excuse.
    """

    summary: str
    satisfied_by: str
    skip_patterns: list[str] = Field(default_factory=list)


class SelectionConfig(BaseModel):
    """Typed view of ``tools/test_selection.toml`` (CLAUDE.md §2 — Pydantic for config)."""

    full_run_globs: list[str] = Field(default_factory=list)
    ignore_globs: list[str] = Field(default_factory=list)
    isolate_globs: list[str] = Field(default_factory=list)
    extra_triggers: dict[str, list[str]] = Field(default_factory=dict)
    guards: dict[str, list[str]] = Field(default_factory=dict)
    requirement_globs: dict[str, list[str]] = Field(default_factory=dict)
    capability_gaps: dict[str, CapabilityGap] = Field(default_factory=dict)
    ros_live_gaps: dict[str, CapabilityGap] = Field(default_factory=dict)


class SelectionResult(BaseModel):
    """Outcome of a selection pass.

    ``targets`` is the sorted, de-duplicated set of pytest paths to run, and
    ``reasons`` explains *why* each was picked (CLAUDE.md §1.4). When
    ``full_run`` is true, ``targets`` is every test root in the repo.

    ``isolated_targets`` is the subset of in-scope tests that must run in their
    OWN pytest process (``isolate_globs`` — fork-in-threaded-process crashers,
    issue #24). They are removed from ``targets`` so a broad partition never
    collects them; the caller runs each one separately. On a ``full_run`` they
    are still reported (the full-suite invocation must exclude and re-run them).
    """

    full_run: bool = False
    full_run_reason: str | None = None
    affected_packages: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    isolated_targets: list[str] = Field(default_factory=list)
    requirement_targets: dict[str, list[str]] = Field(default_factory=dict)
    reasons: dict[str, list[str]] = Field(default_factory=dict)


def load_config(path: Path) -> SelectionConfig:
    """Load and validate the selection config from a TOML file."""
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return SelectionConfig.model_validate(raw)


def _dist_to_import(dist: str) -> str:
    """``openral-core`` → ``openral_core`` (distribution name → import name)."""
    return dist.replace("-", "_")


def package_dir_import_names(repo_root: Path) -> dict[str, str]:
    """Map each ``python/<dir>`` to its import name (the ``src/openral_*`` dir).

    Example:
        >>> names = package_dir_import_names(REPO_ROOT)
        >>> names["python/core"]
        'openral_core'
    """
    out: dict[str, str] = {}
    for pkg_dir in sorted((repo_root / "python").glob("*")):
        if not pkg_dir.is_dir():
            continue
        src_candidates = sorted((pkg_dir / "src").glob("openral_*"))
        if src_candidates:
            rel = pkg_dir.relative_to(repo_root).as_posix()
            out[rel] = src_candidates[0].name
    return out


def build_dependency_graph(repo_root: Path) -> dict[str, set[str]]:
    """Derive ``import-name -> {direct openral dependency import-names}``.

    Read straight from each ``python/<pkg>/pyproject.toml``; the graph is never
    written down by hand, so it cannot fall out of sync with the workspace.
    """
    graph: dict[str, set[str]] = {}
    for pkg_dir in sorted((repo_root / "python").glob("*")):
        pyproject = pkg_dir / "pyproject.toml"
        if not pyproject.is_dir() and pyproject.exists():
            src_candidates = sorted((pkg_dir / "src").glob("openral_*"))
            if not src_candidates:
                continue
            import_name = src_candidates[0].name
            text = pyproject.read_text(encoding="utf-8")
            deps = {
                _dist_to_import(m.group(0))
                for m in _DEP_RE.finditer(text)
                if _dist_to_import(m.group(0)) != import_name
            }
            graph[import_name] = deps
    return graph


def ros_dir_import_names(repo_root: Path) -> dict[str, set[str]]:
    """Map each ``packages/<dir>`` to the import names it provides.

    ``packages/msgs`` has no Python source: colcon generates ``openral_msgs``.

    Example:
        >>> ros_dir_import_names(REPO_ROOT)["packages/world_state"]
        {'openral_world_state_ros'}
    """
    out: dict[str, set[str]] = {}
    for pkg_dir in sorted((repo_root / "packages").glob("*")):
        if (pkg_dir / "package.xml").is_file():
            names = {init.parent.name for init in pkg_dir.glob("openral_*/__init__.py")}
            if pkg_dir.name == "msgs":
                names.add("openral_msgs")
            out[pkg_dir.relative_to(repo_root).as_posix()] = names
    return out


def _source_imports(root: Path) -> set[str]:
    """Every ``openral_*`` import in the non-test Python sources under ``root``."""
    return {
        m.group(1)
        for path in root.rglob("*.py")
        if not {"test", "tests"} & set(path.relative_to(root).parts)
        for m in _IMPORT_RE.finditer(path.read_text(encoding="utf-8"))
    }


def add_ros_packages(repo_root: Path, graph: dict[str, set[str]]) -> dict[str, set[str]]:
    """``graph`` plus the ROS packages, with edges read from real imports.

    A ROS package declares its Python dependencies in no pyproject, so its edges
    are its sources' imports; a ``python/`` package that imports a ROS package
    (``openral_msgs``, ``openral_safety``) gets that edge too. A directory with no
    Python module of its own is keyed by its path.
    """
    ros = ros_dir_import_names(repo_root)
    ros_names = set().union(*ros.values())
    out = {name: set(deps) for name, deps in graph.items()}
    for rel, import_name in package_dir_import_names(repo_root).items():
        out[import_name] |= _source_imports(repo_root / rel / "src") & ros_names
    for rel, names in ros.items():
        deps = _source_imports(repo_root / rel)
        for name in names or {rel}:
            out[name] = deps - {name}
    return out


def transitive_dependents(graph: dict[str, set[str]], changed: set[str]) -> set[str]:
    """All packages that (transitively) depend on any package in ``changed``.

    The returned set includes ``changed`` itself. Edit ``openral_core`` and
    every package importing it — directly or through a chain — comes back.

    Example:
        >>> g = {"a": set(), "b": {"a"}, "c": {"b"}}
        >>> sorted(transitive_dependents(g, {"a"}))
        ['a', 'b', 'c']
    """
    # Reverse the edges: dep -> {packages that depend on it}.
    reverse: dict[str, set[str]] = defaultdict(set)
    for pkg, deps in graph.items():
        for dep in deps:
            reverse[dep].add(pkg)
    seen = set(changed)
    stack = list(changed)
    while stack:
        node = stack.pop()
        for dependent in reverse.get(node, set()):
            if dependent not in seen:
                seen.add(dependent)
                stack.append(dependent)
    return seen


def find_test_roots(repo_root: Path) -> list[str]:
    """Every directory that holds tests: what a full run must cover."""
    roots = [
        repo_root / "tests",
        *(repo_root / "python").glob("*/tests"),
        *(repo_root / "packages").glob("*/test"),
    ]
    return sorted(root.relative_to(repo_root).as_posix() for root in roots if root.is_dir())


def read_tests(repo_root: Path) -> dict[str, str]:
    """The source text of every test file, by repo-relative path."""
    return {
        path.relative_to(repo_root).as_posix(): path.read_text(encoding="utf-8")
        for root in find_test_roots(repo_root)
        for path in sorted((repo_root / root).rglob("test_*.py"))
    }


def map_test_imports(repo_root: Path) -> dict[str, set[str]]:
    """Map each test file to the ``openral_*`` packages it imports.

    This is what lets a change to ``openral_hal`` pull in the integration test
    that imports it even though that test lives under the shared ``tests/``
    tree rather than ``python/hal/tests``.
    """
    return {
        rel: imports
        for rel, text in read_tests(repo_root).items()
        if (imports := {m.group(1) for m in _IMPORT_RE.finditer(text)})
    }


def map_test_path_parts(repo_root: Path) -> dict[str, set[str]]:
    """Map each test file to the path parts its string literals name."""
    return {rel: set(_PATH_PART_RE.findall(text)) for rel, text in read_tests(repo_root).items()}


def find_tests_naming_path(rel: str, path_parts: dict[str, set[str]]) -> set[str]:
    """Test files that read ``rel`` by path, which no import can reveal.

    A test matches when it names the path's top directory and the part below it
    (``"packages" / "msgs"``, ``"robots/openarm/..."``), or the file itself under
    ``scenes/``, whose subdirectories are too coarse. For a file directly in a
    top directory (``scripts/install.sh``) the directory is enough, because such
    tests glob it. Support files under ``tests/`` match by file name, else by
    their directory's. Package sources are left to the import graph.

    Example:
        >>> path_parts = {"tests/unit/test_a.py": {"cpp", "kernel", "k.hpp"}}
        >>> find_tests_naming_path("cpp/kernel/src/k.cpp", path_parts)
        {'tests/unit/test_a.py'}
        >>> find_tests_naming_path("cpp/other/o.cpp", path_parts)
        set()
    """
    parts = rel.split("/")
    if parts[0] == "python":
        return set()
    if parts[0] == "tests":
        if parts[-1].endswith(".py"):
            return set()
        by_name = {test for test, named in path_parts.items() if parts[-1] in named}
        return by_name or {test for test, named in path_parts.items() if parts[-2] in named}
    if len(parts) == 1:
        wanted = {rel}
    elif len(parts) == 2:
        wanted = {parts[0]}
    else:
        wanted = {parts[0], parts[-1] if parts[0] == "scenes" else parts[1]}
    return {test for test, named in path_parts.items() if wanted <= named}


def _classify_path(rel: str, dir_imports: dict[str, str]) -> tuple[str, str] | None:
    """Classify a changed path. Returns ``(kind, key)`` or ``None`` (non-source).

    ``kind`` ∈ {``package`` (key = import name), ``ros`` (key = packages/<name>),
    ``test`` (key = the test path itself), ``unattributed-source``}.
    """
    if rel.startswith("python/"):
        for pkg_rel, import_name in dir_imports.items():
            if rel.startswith(pkg_rel + "/"):
                if "/tests/" in rel or rel.endswith("/tests"):
                    # A real test module is a precise node id. A support file
                    # (``__init__.py``, test helpers — ``conftest.py`` is a
                    # full-run glob) or a *deleted* test path can't be one, so
                    # fall back to the package's tests dir: it observes the
                    # change and always exists.
                    name = Path(rel).name
                    is_test_module = name.startswith("test_") and name.endswith(".py")
                    return ("test", rel if is_test_module else f"{pkg_rel}/tests")
                return ("package", import_name)
    if rel.startswith("packages/"):
        parts = rel.split("/")
        if len(parts) >= 2:
            return ("ros", f"packages/{parts[1]}")
    if rel.startswith("tests/") and Path(rel).name.startswith("test_"):
        return ("test", rel)
    if Path(rel).suffix in _SOURCE_SUFFIXES:
        return ("unattributed-source", rel)
    return None


def _isolate_files(repo_root: Path, config: SelectionConfig) -> list[str]:
    """Repo-relative paths of every existing file matching an ``isolate_glob``.

    Globs are resolved against the working tree (literal paths resolve to
    themselves), so a stale entry pointing at a deleted file is silently dropped
    rather than handed to pytest as a phantom target.
    """
    matched: set[str] = set()
    for glob in config.isolate_globs:
        for path in repo_root.glob(glob):
            if path.is_file():
                matched.add(path.relative_to(repo_root).as_posix())
    return sorted(matched)


def _in_scope_isolated(targets: set[str], isolate_files: list[str]) -> list[str]:
    """Isolate files a selected ``targets`` set would actually execute.

    A file is in scope when it is itself a target or lives under a selected
    directory target (e.g. ``tests/unit`` from a fixture trigger). Files no
    selected target reaches are left out — isolating them would run tests the
    diff never selected, defeating the point of selective execution.
    """
    in_scope: list[str] = []
    for rel in isolate_files:
        for tgt in targets:
            if rel == tgt or rel.startswith(tgt.rstrip("/") + "/"):
                in_scope.append(rel)
                break
    return sorted(in_scope)


def _targets_matching_globs(repo_root: Path, globs: list[str]) -> set[str]:
    matched: set[str] = set()
    for glob in globs:
        for path in repo_root.glob(glob):
            if path.is_file():
                matched.add(path.relative_to(repo_root).as_posix())
    return matched


def _requirement_targets(
    repo_root: Path,
    config: SelectionConfig,
    targets: set[str],
    isolated_targets: list[str],
    *,
    full_run: bool,
) -> dict[str, list[str]]:
    """Selected pytest targets that need an opt-in dependency group.

    ``targets`` mixes FILE paths (top-level ``tests/`` files from the import
    scan) and DIRECTORY paths (a package's ``tests/`` dir, or an
    ``extra_triggers`` value like ``tests/unit``). A requirement glob names a
    file and never matches a directory string, so directory targets are
    expanded to the concrete lane files beneath them first — otherwise a
    lane-owned file reachable only via a directory target silently runs in
    the cheap partition (no optional stack) and skips: selected, never
    executed, green (issue #163).
    """
    selected = set(isolated_targets)
    if full_run:
        for globs in config.requirement_globs.values():
            selected.update(_targets_matching_globs(repo_root, globs))
    else:
        selected.update(targets)
        dir_targets = [t for t in targets if (repo_root / t).is_dir()]
        if dir_targets:
            prefixes = tuple(t.rstrip("/") + "/" for t in dir_targets)
            for globs in config.requirement_globs.values():
                selected.update(
                    hit
                    for hit in _targets_matching_globs(repo_root, globs)
                    if hit.startswith(prefixes)
                )

    out: dict[str, list[str]] = {}
    for requirement, globs in config.requirement_globs.items():
        hits = sorted(
            target for target in selected if any(fnmatch.fnmatch(target, glob) for glob in globs)
        )
        if hits:
            out[requirement] = hits
    return out


def _full_run_result(
    repo_root: Path,
    config: SelectionConfig,
    *,
    reason: str,
    isolate_files: list[str],
) -> SelectionResult:
    """Build the ``full_run`` verdict, WITH every opt-in lane expanded.

    A blast-radius change (root ``pyproject.toml``, ``uv.lock``) is a
    dependency change — the thing the lanes exist to check — so it gets
    every lane; ones a hosted runner can't satisfy are declared and reported
    rather than left empty and silently skipped (issue #163).
    """
    return SelectionResult(
        full_run=True,
        full_run_reason=reason,
        targets=find_test_roots(repo_root),
        isolated_targets=isolate_files,
        requirement_targets=_requirement_targets(
            repo_root, config, set(), isolate_files, full_run=True
        ),
    )


def select(
    repo_root: Path,
    changed_files: list[str],
    config: SelectionConfig,
) -> SelectionResult:
    """Resolve a list of changed repo-relative paths to pytest targets."""
    isolate_files = _isolate_files(repo_root, config)

    # 1. Blast radius — any match forces a full run: report the isolate files
    #    for separate execution and expand every opt-in lane (issue #163).
    #    Lanes a hosted runner can't satisfy are handled via the declared
    #    `[capability_gaps]`, not by selecting nothing here.
    for rel in changed_files:
        for glob in config.full_run_globs:
            if fnmatch.fnmatch(rel, glob):
                return _full_run_result(
                    repo_root,
                    config,
                    reason=f"{rel} matches full-run glob {glob!r}",
                    isolate_files=isolate_files,
                )

    dir_imports = package_dir_import_names(repo_root)
    ros_imports = ros_dir_import_names(repo_root)
    graph = add_ros_packages(repo_root, build_dependency_graph(repo_root))
    path_parts = map_test_path_parts(repo_root)
    test_imports = map_test_imports(repo_root)

    changed_pkgs: set[str] = set()
    direct_tests: set[str] = set()
    reasons: dict[str, list[str]] = defaultdict(list)

    for rel in changed_files:
        hits: dict[str, str] = {
            test: f"names the changed path {rel}"
            for test in find_tests_naming_path(rel, path_parts)
        }
        for glob, trigger_targets in config.extra_triggers.items():
            if fnmatch.fnmatch(rel, glob):
                hits.update({tgt: f"fixture {rel} matches {glob!r}" for tgt in trigger_targets})

        inert = any(fnmatch.fnmatch(rel, glob) for glob in config.ignore_globs)
        kind, key = (None if inert else _classify_path(rel, dir_imports)) or ("", "")
        observed = inert
        if kind in ("package", "ros"):
            names = {key} if kind == "package" else ros_imports.get(key) or {key}
            changed_pkgs |= names
            observed = any(names & imports for imports in test_imports.values())
            if kind == "ros" and (repo_root / key / "test").is_dir():
                hits[f"{key}/test"] = f"ROS package {key} changed"
        elif kind == "test":
            hits[key] = f"test file {rel} changed"

        guards: dict[str, str] = {
            tgt: f"checks a rule over {glob!r}"
            for glob, guard_targets in config.guards.items()
            if not inert and fnmatch.fnmatch(rel, glob)
            for tgt in guard_targets
        }
        for tgt, why in (guards | hits).items():
            direct_tests.add(tgt)
            reasons[tgt].append(why)
        # Fail safe (CLAUDE.md §1.4): a path nothing observes, and that nobody
        # declared inert, has an unknown blast radius. Same contract as the
        # full-run globs above, lanes included (issue #163).
        if kind == "unattributed-source" or not (hits or observed):
            return _full_run_result(
                repo_root,
                config,
                reason=f"unattributed change: {rel}",
                isolate_files=isolate_files,
            )

    affected = transitive_dependents(graph, changed_pkgs)

    targets: set[str] = set(direct_tests)

    # 2. Per-package test dirs for affected packages.
    package_dirs = [(rel, {name}, "tests") for rel, name in dir_imports.items()]
    package_dirs += [(rel, names or {rel}, "test") for rel, names in ros_imports.items()]
    for pkg_rel, names, test_dir in package_dirs:
        if names & affected and (repo_root / pkg_rel / test_dir).is_dir():
            tgt = f"{pkg_rel}/{test_dir}"
            targets.add(tgt)
            verb = "changed" if names & changed_pkgs else "depends on a changed package"
            reasons[tgt].append(f"package {', '.join(sorted(names))} {verb}")

    # 3. Test files whose imports intersect the affected packages.
    for test_rel, imports in test_imports.items():
        if imports & affected:
            targets.add(test_rel)
            hit = sorted(imports & affected)
            reasons[test_rel].append(f"imports affected package(s): {', '.join(hit)}")

    # A diff lists deleted paths too; never hand pytest a target that no longer
    # exists on disk — one missing path aborts the entire session with
    # "file or directory not found" (CLAUDE.md §1.4: drop the dead target
    # rather than let a deletion mask every other selection). Done before the
    # isolation peel below so a deleted path can never be reported as isolated.
    targets = {tgt for tgt in targets if (repo_root / tgt).exists()}
    # A selected directory already covers the files in it.
    dirs = tuple(f"{tgt}/" for tgt in targets if (repo_root / tgt).is_dir())
    targets = {tgt for tgt in targets if not tgt.startswith(dirs)}

    # 4. Peel fork-in-threaded-process crashers into their own process (#24).
    #    Removed from `targets` so no broad partition collects them; a directory
    #    target that *contains* one stays (the caller --ignores it there).
    isolated = _in_scope_isolated(targets, isolate_files)
    targets -= set(isolated)
    for rel in isolated:
        reasons[rel].append("isolated: forks a multiprocessing pool (issue #24)")

    return SelectionResult(
        full_run=False,
        affected_packages=sorted(affected),
        targets=sorted(targets),
        isolated_targets=isolated,
        requirement_targets=_requirement_targets(
            repo_root, config, targets, isolated, full_run=False
        ),
        reasons={k: reasons[k] for k in sorted({*targets, *isolated})},
    )


def changed_files_from_git(base: str, head: str, repo_root: Path) -> list[str]:
    """Repo-relative paths changed between ``base`` and ``head`` (merge-base diff)."""
    result = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...{head}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in result.stdout.splitlines() if line.strip()]


def _render_human(result: SelectionResult) -> str:
    if result.full_run:
        return f"FULL RUN — {result.full_run_reason}"
    if not result.targets and not result.isolated_targets:
        return "No tests selected (no code paths affected)."
    lines = [f"Affected packages: {', '.join(result.affected_packages) or '(none)'}", ""]
    lines.append(f"Selected {len(result.targets)} pytest target(s):")
    for tgt in result.targets:
        lines.append(f"  • {tgt}")
        for reason in result.reasons.get(tgt, []):
            lines.append(f"      ← {reason}")
    if result.isolated_targets:
        lines.append("")
        lines.append(
            f"{len(result.isolated_targets)} isolated target(s) (own process — issue #24):"
        )
        for tgt in result.isolated_targets:
            lines.append(f"  • {tgt}")
            for reason in result.reasons.get(tgt, []):
                lines.append(f"      ← {reason}")
    if result.requirement_targets:
        lines.append("")
        lines.append("Opt-in dependency lanes:")
        for requirement, targets in sorted(result.requirement_targets.items()):
            lines.append(f"  • {requirement}: {' '.join(targets)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base", default="origin/master", help="diff base ref (default: origin/master)"
    )
    parser.add_argument("--head", default="HEAD", help="diff head ref (default: HEAD)")
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="explicit changed paths (bypasses git diff; useful for testing)",
    )
    parser.add_argument(
        "--github-output",
        action="store_true",
        help="emit GitHub Actions outputs (full_run, targets) to $GITHUB_OUTPUT",
    )
    args = parser.parse_args(argv)

    config = load_config(REPO_ROOT / "tools" / "test_selection.toml")
    if args.files is not None:
        changed = list(args.files)
    else:
        changed = changed_files_from_git(args.base, args.head, REPO_ROOT)

    result = select(REPO_ROOT, changed, config)

    if args.github_output:
        import json
        import os

        out_path = os.environ.get("GITHUB_OUTPUT")
        payload = {
            "full_run": "true" if result.full_run else "false",
            "targets": " ".join(result.targets),
            "targets_json": json.dumps(result.targets),
            "isolated_targets": " ".join(result.isolated_targets),
            "isolated_targets_json": json.dumps(result.isolated_targets),
            "requirement_targets_json": json.dumps(result.requirement_targets),
            "any": (
                "true"
                if (result.full_run or result.targets or result.isolated_targets)
                else "false"
            ),
        }
        for requirement, targets in result.requirement_targets.items():
            safe = requirement.replace("-", "_")
            payload[f"requires_{safe}"] = "true"
            payload[f"{safe}_targets"] = " ".join(targets)
            payload[f"{safe}_targets_json"] = json.dumps(targets)
        # One matrix-ready entry per non-empty lane, so the workflow can fan
        # opt-in dependency lanes out across parallel jobs (`fromJSON` into a
        # `matrix.include`) instead of running them serially in one job. Same
        # data as the per-lane `<lane>_targets` outputs above, reshaped — not
        # a second source of truth.
        payload["lanes"] = json.dumps(
            [
                {"lane": requirement, "targets": " ".join(targets)}
                for requirement, targets in result.requirement_targets.items()
                if targets
            ]
        )
        if out_path:
            with open(out_path, "a", encoding="utf-8") as fh:
                for key, value in payload.items():
                    fh.write(f"{key}={value}\n")
        print(json.dumps({**payload, "full_run_reason": result.full_run_reason}, indent=2))
    else:
        print(_render_human(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
