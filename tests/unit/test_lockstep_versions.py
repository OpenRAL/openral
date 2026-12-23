"""Lockstep versioning contract across the workspace.

Every distributable package shares one SemVer number (what ``release-pypi.yml``
publishes and a ``v*.*.*`` tag names), and every inter-package dependency pins
that exact number with ``==`` — ``[tool.uv.sources]`` resolves siblings for
local dev but is stripped at build time, so an unpinned sibling lets pip mix
release versions. Both numbers are rewritten by release-please via the
``x-release-please-*`` annotations; a package missing one, or absent from
``extra-files``, silently stops being bumped.

Coverage: root/``python/*`` ``[project] version`` match; ``openral-*`` deps
pinned ``==``; every package in the ``release-pypi.yml`` publish matrix and in
``release-please-config.json`` with its annotations; manifest/tree/``uv.lock``
agree; no hardcoded ``__version__``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import tomllib
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIRS = sorted(
    p for p in (REPO_ROOT / "python").glob("*") if (p / "pyproject.toml").is_file()
)

# `openral-core==0.2.0` / `openral-observability[dashboard]==0.2.0` → name, extras, specifier.
_SIBLING_RE = re.compile(r"^(openral-[a-z0-9-]+)(\[[a-z0-9,-]+\])?(.*)$")


def _pyproject(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _root_version() -> str:
    version = _pyproject(REPO_ROOT / "pyproject.toml")["project"]["version"]
    assert isinstance(version, str)
    return version


def test_package_dirs_discovered() -> None:
    """Guard the parametrisation itself — an empty sweep would pass vacuously."""
    # 13 members since python/wam left the workspace (ADR-0104).
    assert len(PACKAGE_DIRS) >= 13, f"expected the full workspace, found {PACKAGE_DIRS}"


@pytest.mark.parametrize("pkg_dir", PACKAGE_DIRS, ids=lambda p: p.name)
def test_package_version_matches_root(pkg_dir: Path) -> None:
    """Every workspace member carries the root's version."""
    version = _pyproject(pkg_dir / "pyproject.toml")["project"]["version"]
    assert version == _root_version(), (
        f"{pkg_dir.name} is at {version}, root is at {_root_version()}. "
        "Releases are lockstep — bump every pyproject together."
    )


@pytest.mark.parametrize("pkg_dir", PACKAGE_DIRS, ids=lambda p: p.name)
def test_sibling_dependencies_pin_the_lockstep_version(pkg_dir: Path) -> None:
    """Inter-package deps pin ``==<lockstep version>``, extras included."""
    expected = f"=={_root_version()}"
    project = _pyproject(pkg_dir / "pyproject.toml")["project"]
    deps: list[str] = list(project.get("dependencies", []))
    for group in project.get("optional-dependencies", {}).values():
        deps.extend(group)

    for dep in deps:
        match = _SIBLING_RE.match(dep.strip())
        if match is None:
            continue  # third-party dependency — versioned on its own cadence.
        name, _extras, specifier = match.groups()
        assert specifier == expected, (
            f"{pkg_dir.name} declares {dep!r}; expected {name}{_extras or ''}{expected}. "
            "Unpinned siblings let pip mix release versions at install time."
        )


def test_every_package_is_in_the_publish_matrix() -> None:
    """A new ``python/<name>`` package must also be published."""
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/release-pypi.yml").read_text())
    published = set(workflow["jobs"]["publish"]["strategy"]["matrix"]["package"])
    expected = {f"python/{p.name}" for p in PACKAGE_DIRS}
    assert expected == published, (
        f"publish matrix drift — missing: {sorted(expected - published)}, "
        f"stale: {sorted(published - expected)}"
    )


def test_publishing_waits_for_an_unlocked_wheel_install() -> None:
    """The wheels run against today's PyPI before any of them is published."""
    jobs = yaml.safe_load((REPO_ROOT / ".github/workflows/release-pypi.yml").read_text())["jobs"]
    assert "wheel-install" in jobs["build"]["needs"]
    assert "build" in jobs["publish"]["needs"]
    called = REPO_ROOT / jobs["wheel-install"]["uses"]
    steps = yaml.safe_load(called.read_text())["jobs"]["built"]["steps"]
    assert any("tools/check_wheel_install.sh" in s.get("run", "") for s in steps)


def test_only_a_job_that_runs_no_repository_code_can_publish() -> None:
    """The OIDC token publishes 13 projects; a build dependency must not reach it."""
    jobs = yaml.safe_load((REPO_ROOT / ".github/workflows/release-pypi.yml").read_text())["jobs"]
    holders = [n for n, j in jobs.items() if "id-token" in (j.get("permissions") or {})]
    assert holders == ["publish"]
    used = [step.get("uses", "a run step").split("@")[0] for step in jobs["publish"]["steps"]]
    assert used == ["actions/download-artifact", "pypa/gh-action-pypi-publish"]


def _git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    return subprocess.run(
        ["git", *identity, *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def _release_ref(repo: Path, **env: str) -> subprocess.CompletedProcess[str]:
    base = {k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")}
    return subprocess.run(
        ["bash", str(REPO_ROOT / "tools/check_release_ref.sh")],
        cwd=repo,
        env={**base, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def test_real_pypi_takes_only_the_tagged_version_from_master(tmp_path: Path) -> None:
    """A tag push used to publish any commit under any number."""
    resolve = yaml.safe_load((REPO_ROOT / ".github/workflows/release-pypi.yml").read_text())
    guard = resolve["jobs"]["resolve"]["steps"][-1]["run"]
    assert "tools/check_release_ref.sh" in guard.split('echo "index=pypi"')[0]

    version = _root_version()
    _git(tmp_path, "init", "-q", "-b", "master")
    shutil.copy(REPO_ROOT / "pyproject.toml", tmp_path)
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "release")
    _git(tmp_path, "update-ref", "refs/remotes/origin/master", "HEAD")
    assert "is not the commit tagged" in _release_ref(tmp_path).stdout  # a dispatch, untagged

    _git(tmp_path, "tag", f"v{version}")
    on_tag = {"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": f"v{version}"}
    assert _release_ref(tmp_path, **on_tag).returncode == 0
    wrong = _release_ref(tmp_path, GITHUB_REF_TYPE="tag", GITHUB_REF_NAME="v99.0.0")
    assert wrong.returncode == 1 and "does not match the version" in wrong.stdout

    _git(tmp_path, "commit", "-qm", "unreviewed", "--allow-empty")
    late = _release_ref(tmp_path, GITHUB_REF_TYPE="branch", GITHUB_REF_NAME="master")
    assert late.returncode == 1, "master has moved past the tag"
    _git(tmp_path, "tag", "-f", f"v{version}")
    off_master = _release_ref(tmp_path, **on_tag)
    assert off_master.returncode == 1 and "not on master" in off_master.stdout


def _release_please_config() -> dict[str, Any]:
    config: dict[str, Any] = json.loads(
        (REPO_ROOT / "release-please-config.json").read_text(encoding="utf-8")
    )
    return config


def test_every_package_is_an_extra_file() -> None:
    """release-please only rewrites what ``extra-files`` names."""
    extra = set(_release_please_config()["packages"]["."]["extra-files"])
    expected = {f"python/{p.name}/pyproject.toml" for p in PACKAGE_DIRS}
    assert expected == extra, (
        f"release-please extra-files drift — missing: {sorted(expected - extra)}, "
        f"stale: {sorted(extra - expected)}. An unlisted package never gets bumped."
    )


def test_commit_search_depth_reaches_the_last_release() -> None:
    """release-please reads at most ``commit-search-depth`` commits (default 500).

    It counts every commit in the range, merged-branch commits included, not just
    first-parent ones. Older commits drop out of the release notes without a
    warning: v0.4.0 covered 1017 commits and lost 316 entries at 500, 23 at 1000.
    """
    depth = _release_please_config().get("commit-search-depth", 500)
    manifest = json.loads((REPO_ROOT / ".release-please-manifest.json").read_text(encoding="utf-8"))
    tag = f"v{manifest['.']}"
    since = subprocess.run(
        ["git", "rev-list", "--count", f"{tag}..HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if since.returncode != 0:
        pytest.skip(f"{tag} is not in this checkout's history (shallow clone or unreleased)")
    assert int(since.stdout) < depth, (
        f"{since.stdout.strip()} commits since {tag}, but release-please reads only "
        f"{depth}: raise commit-search-depth in release-please-config.json"
    )


@pytest.mark.parametrize("pkg_dir", PACKAGE_DIRS, ids=lambda p: p.name)
def test_package_carries_release_please_annotations(pkg_dir: Path) -> None:
    """The ``version`` line and any sibling block are annotated for the updater.

    release-please's generic updater rewrites *only* annotated lines, so a
    missing marker fails open — the file keeps the old version with no error.
    """
    lines = (pkg_dir / "pyproject.toml").read_text(encoding="utf-8").split("\n")

    version_lines = [ln for ln in lines if ln.startswith("version = ")]
    assert len(version_lines) == 1, (
        f"{pkg_dir.name}: expected one version line, got {version_lines}"
    )
    assert version_lines[0].endswith("# x-release-please-version"), (
        f"{pkg_dir.name}: {version_lines[0]!r} is missing the "
        "`# x-release-please-version` annotation — it would not be bumped."
    )

    sibling_idx = [i for i, ln in enumerate(lines) if _SIBLING_RE.match(ln.strip().strip('",'))]
    if not sibling_idx:
        return  # no siblings (core, observability) — nothing to fence.

    starts = [i for i, ln in enumerate(lines) if ln.strip() == "# x-release-please-start-version"]
    ends = [i for i, ln in enumerate(lines) if ln.strip() == "# x-release-please-end"]
    assert len(starts) == 1 and len(ends) == 1, (
        f"{pkg_dir.name}: expected exactly one start/end annotation pair, "
        f"got {len(starts)} start(s) and {len(ends)} end(s)."
    )
    assert starts[0] < min(sibling_idx) and max(sibling_idx) < ends[0], (
        f"{pkg_dir.name}: sibling pins fall outside the "
        "x-release-please-start-version block, so they would not be bumped."
    )


def test_manifest_matches_the_tree() -> None:
    """``.release-please-manifest.json`` is release-please's view of "now"."""
    manifest = json.loads((REPO_ROOT / ".release-please-manifest.json").read_text(encoding="utf-8"))
    assert manifest["."] == _root_version(), (
        f"manifest says {manifest['.']}, root pyproject says {_root_version()}. "
        "release-please computes the next bump from the manifest — they must agree."
    )


def test_uv_lock_records_the_lockstep_version() -> None:
    """``uv.lock`` pins every workspace member at the tree's version.

    release-please rewrites pyprojects textually and cannot regenerate a lock
    file, so the two drifted for two releases: master shipped 0.3.1 pyprojects
    against a lock still naming 0.2.0, and `uv sync --frozen` happily installed
    the stale metadata. release-please.yml now runs `uv lock` on the release
    branch; this test is what fails if that step is dropped or silently stops
    working.
    """
    lock = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    # Each workspace member is a `[[package]]` whose source is the local tree.
    members = re.findall(
        r'^name = "(openral[a-z-]*)"\nversion = "([^"]+)"\nsource = \{ (?:editable|virtual)',
        lock,
        re.M,
    )
    assert len(members) >= len(PACKAGE_DIRS), (
        f"expected every workspace member in uv.lock, found {members}"
    )
    stale = {name: version for name, version in members if version != _root_version()}
    assert not stale, (
        f"uv.lock is a release behind for {stale}; the tree is at {_root_version()}. "
        "Run `uv lock` and commit the result."
    )


@pytest.mark.parametrize("pkg_dir", PACKAGE_DIRS, ids=lambda p: p.name)
def test_dunder_version_is_derived_not_hardcoded(pkg_dir: Path) -> None:
    """``__version__`` reads ``importlib.metadata``, never a literal.

    release-please rewrites `pyproject.toml`, not source. Eleven packages
    carried a hand-written ``__version__ = "0.2.0"`` that nothing bumped, so
    two releases later the runtime still announced 0.2.0 while the wheel said
    0.3.1 — and ``test_smoke.py``'s metadata comparison failed on master. A
    literal here is a second source of truth; there is only one.
    """
    src = pkg_dir / "src"
    for init in src.glob("*/__init__.py"):
        for line in init.read_text(encoding="utf-8").split("\n"):
            if not line.startswith("__version__"):
                continue
            assert not re.match(r'^__version__\s*=\s*["\']', line), (
                f"{init.relative_to(REPO_ROOT)}: {line!r} hardcodes the version. "
                'Use `_pkg_version("<dist-name>")` from importlib.metadata — '
                "release-please only rewrites pyproject.toml."
            )


def test_selective_tests_short_circuit_the_release_pr() -> None:
    """The release PR is version churn only, and must not drag in the sim lanes.

    Rewriting all 15 pyprojects matches the ``pyproject.toml`` full-run glob and
    marks every package changed, which would otherwise select the whole suite
    plus every opt-in lane — including ones whose sidecars a hosted runner
    cannot provision. The guard lives in the shared ``select-tests`` composite
    action, which both workflows' ``select`` jobs run and every downstream job
    (``core_full``, ``core_selected``, ``lane``) and gate (``select-and-test``,
    ``heavy-lanes``) keys off via ``needs.select.outputs``.

    Both gates use ``if: always()`` rather than skipping outright: a job
    skipped by an ``if:`` reports "success" to required-status-check
    evaluation, so a failed ``select`` must not auto-skip them.
    """
    selective = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/test-selective.yml").read_text(encoding="utf-8")
    )
    heavy = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/heavy-lanes.yml").read_text(encoding="utf-8")
    )

    assert selective["jobs"]["select-and-test"]["if"] == "always()", (
        "select-and-test is a required check; without `if: always()` a failed "
        "`select` makes GitHub auto-skip it — and a skipped job reports success."
    )
    assert heavy["jobs"]["heavy-lanes"]["if"] == "always()", (
        "heavy-lanes is a required check; a failed `lanes-select` must not auto-skip it"
    )

    for workflow, job in ((selective, "select"), (heavy, "lanes-select")):
        steps = workflow["jobs"][job]["steps"]
        assert any(s.get("uses") == "./.github/actions/select-tests" for s in steps), (
            "every select job must go through the shared select-tests action"
        )

    action = yaml.safe_load(
        (REPO_ROOT / ".github/actions/select-tests/action.yml").read_text(encoding="utf-8")
    )
    select = next(s for s in action["runs"]["steps"] if s.get("id") == "select")
    assert select["env"]["HEAD_REF"] == "${{ github.head_ref || github.ref_name }}", (
        "the release-PR guard reads the head branch from HEAD_REF — head_ref on "
        "pull_request, the dispatched branch on heavy-lanes' workflow_dispatch"
    )
    # release-please names the branch from RELEASE_PLEASE_BRANCH_PREFIX,
    # "release-please--branches"; the guard globs the shorter prefix so the
    # --components-- variant is covered too.
    assert "release-please--*)" in select["run"], (
        "the select step must short-circuit release-please's branch"
    )
    # A merge-queue ref is gh-readonly-queue/..., never the PR branch: there the
    # version-churn diff check must decide alone, or the release PR's queue
    # entry would select every lane (some unprovisionable on hosted runners).
    assert 'if [ "$EVENT_NAME" = merge_group ]; then candidate=release-please--' in select["run"]
    for output in ("any=false", "full_run=false", "lanes=[]"):
        assert output in select["run"], (
            f"the guard must emit {output!r} — the heavy-lanes gate reads full_run, "
            "lane is gated on lanes, everything else on any."
        )


def test_heavy_lanes_run_on_merge_queue_entries() -> None:
    """The heavy lanes run on merge-queue entries; a PR run only defers to the queue.

    Issue #807: a sweep used to dispatch the lanes once a PR was 0 commits behind
    master, so N ready PRs merged one CI cycle at a time. A ``merge_group`` entry
    is master + the PRs queued ahead + this one, so the lanes run there. GitHub
    needs every required check green on the PR head before it can be queued, so
    the ``pull_request`` run reports ``heavy-lanes`` WITHOUT running any lane —
    which is only safe because no lane job runs on ``pull_request`` and every
    required check also reports on ``merge_group``. No environment gate either.
    """
    workflows = REPO_ROOT / ".github/workflows"
    heavy = yaml.safe_load((workflows / "heavy-lanes.yml").read_text(encoding="utf-8"))
    # PyYAML parses the bare `on:` key as boolean True.
    assert set(heavy[True]) == {"merge_group", "pull_request", "workflow_dispatch"}
    assert heavy["jobs"]["lanes-select"]["if"] == "github.event_name != 'pull_request'", (
        "lanes are deferred to the merge queue on a PR"
    )
    assert not (workflows / "heavy-lanes-trigger.yml").exists()

    # Every workflow posting a required check (`quality`, `select-and-test`,
    # `heavy-lanes`, `Verify Signed-off-by`) must report on queue entries, or
    # the queue waits for a check that never comes. `test-ros2` builds and tests the
    # safety kernel; it reports there so the ruleset can require it.
    for workflow in (
        "quality.yml",
        "test-selective.yml",
        "heavy-lanes.yml",
        "dco.yml",
        "test-ros2.yml",
    ):
        on = yaml.safe_load((workflows / workflow).read_text(encoding="utf-8"))[True]
        assert "merge_group" in on, f"{workflow}: a required check must run on merge_group"

    for workflow in ("heavy-lanes.yml", "test-selective.yml"):
        jobs = yaml.safe_load((workflows / workflow).read_text(encoding="utf-8"))["jobs"]
        assert all("environment" not in job for job in jobs.values()), (
            f"{workflow}: lanes start automatically, not behind an environment gate"
        )
    selective = yaml.safe_load((workflows / "test-selective.yml").read_text(encoding="utf-8"))
    assert "lane" not in selective["jobs"] and "heavy-lanes" not in selective["jobs"]

    # The queue entry's diff range comes from the merge_group payload.
    action = yaml.safe_load(
        (REPO_ROOT / ".github/actions/select-tests/action.yml").read_text(encoding="utf-8")
    )
    rng = next(s for s in action["runs"]["steps"] if s.get("id") == "range")
    assert rng["env"]["MG_BASE"] == "${{ github.event.merge_group.base_sha }}"
    assert rng["env"]["MG_HEAD"] == "${{ github.event.merge_group.head_sha }}"


def test_release_please_reports_a_stalled_release() -> None:
    """A release that stalls between merge and tag must fail the job, not pass.

    release-please emits no outputs when it finds a merged release PR it cannot
    build a release from, then declines to open a new one. That is byte-for-byte
    the same output as "nothing releasable merged", so the summarise step cannot
    tell them apart from the action alone — it has to ask the repository whether
    a merged PR is still labelled ``autorelease: pending``. v0.3.0 sat stalled
    across two runs while the step reported success, and no tag was ever cut.
    """
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/release-please.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["release-please"]["steps"]
    summarise = next(s for s in steps if s.get("name") == "summarise")
    run = summarise["run"]

    assert "autorelease: pending" in run, (
        "the stalled-release check keys off release-please's pending label"
    )
    assert "--state merged" in run, "only a *merged* pending PR indicates a stall"
    assert "::error::" in run and "exit 1" in run, (
        "a stalled release must fail the job — reporting success is what hid it"
    )
    # The action sets releases_created in manifest mode; release_created is the
    # single-package name. Reading only one silently misses a real release.
    # The "pick release-please outputs" step (id: release) collapses the
    # first attempt and the 5xx retry into one ``released`` output.
    pick = next(s for s in steps if s.get("id") == "release")
    assert "releases_created" in pick["env"]["RELEASED"], (
        "manifest mode reports via releases_created"
    )
    assert summarise["env"]["RELEASED"] == "${{ steps.release.outputs.released }}"
    assert "GH_TOKEN" in summarise["env"], "the label query needs an authenticated gh"
