"""Tests for ``tools/rskill_publisher.py``.

The publisher is a CLI script with no Python package wrapper; imported via
``importlib`` from its file path so the test exercises exactly the script
users invoke with ``uv run python tools/rskill_publisher.py``.

The real ``huggingface_hub`` client talks to a loopback Hub
(``fakes/fake_publish_hub.py``), the network-boundary double of CLAUDE.md §1.11.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from huggingface_hub import close_session

from tests.unit.fakes.fake_hub import use_hub
from tests.unit.fakes.fake_publish_hub import PublishHub, fake_publish_hub

# ── Import the script as a module from its file path ────────────────────────

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PUBLISHER_PATH = _REPO_ROOT / "tools" / "rskill_publisher.py"


def _load_publisher_module() -> types.ModuleType:
    """Import ``tools/rskill_publisher.py`` as a fresh module per test.

    A fresh import is important because the script mutates ``sys.path`` at
    import time; loading it once at module level would leak that mutation
    across the suite.
    """
    spec = importlib.util.spec_from_file_location("_rskill_publisher_under_test", _PUBLISHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def publisher() -> types.ModuleType:
    return _load_publisher_module()


# ── Manifest fixture ────────────────────────────────────────────────────────


# Name follows the enforced grammar rskill-<model>-<robot>-<task>-<quant>
# (hyphens separate segments; tokens use underscores):
# smolvla / so100_follower / tabletop / fp32 (default dtype).
_FIXTURE_NAME = "test/rskill-smolvla-so100-tabletop-fp32"
_VALID_MANIFEST_YAML = f"""\
name: {_FIXTURE_NAME}
version: 0.1.0
license: apache-2.0
role: s1
kind: vla
model_family: smolvla
embodiment_tags: [so100_follower]
scenes: [tabletop]
runtime: pytorch
weights_uri: hf://lerobot/smolvla_base
chunk_size: 16
latency_budget:
  per_chunk_ms: 100.0
actuators_required:
  - kind: joint_position
    control_mode_semantics: {{mode: absolute}}
processors:
  preprocessor_uri: hf://lerobot/smolvla_base/policy_preprocessor.json
  postprocessor_uri: hf://lerobot/smolvla_base/policy_postprocessor.json
paper_url: "https://arxiv.org/abs/2506.01844"
source_repo: "hf://lerobot/smolvla_base"
description: Publisher-test rSkill fixture — picks a cube on so100.
actions:
  - generalist
"""

_VALID_README = """\
# rskill-publisher-fixture

> **OpenRAL rSkill** — a publisher-test fixture wrapping SmolVLA.
> Real README, fully filled in for unit-test coverage.

## Upstream model

Wraps the upstream Apache-2.0 SmolVLA checkpoint at
`hf://lerobot/smolvla_base`. Paper: arxiv:2506.01844. Training data
covers ~1 700 LIBERO demos.

## Supported robots

| Robot | Embodiment tag |
| --- | --- |
| SO-100 follower | so100_follower |

## Sensors required

| Key | Modality |
| --- | --- |
| observation.images.camera1 | RGB |

## Manifest summary

See `rskill.yaml` for the full set of fields.

## License

Apache-2.0 to match the upstream weights.
"""


def _write_skill_dir(
    tmp_path: Path,
    manifest_text: str = _VALID_MANIFEST_YAML,
    *,
    readme: str | None = _VALID_README,
) -> Path:
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    (skill_dir / "rskill.yaml").write_text(manifest_text, encoding="utf-8")
    if readme is not None:
        (skill_dir / "README.md").write_text(readme, encoding="utf-8")
    return skill_dir


# ── _resolve_token ──────────────────────────────────────────────────────────


def test_resolve_token_prefers_explicit_arg(
    publisher: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "from-env")
    monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "from-hub-env")
    assert publisher._resolve_token("from-arg") == "from-arg"


def test_resolve_token_falls_back_to_hf_token_env(
    publisher: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "from-hf-token")
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    assert publisher._resolve_token(None) == "from-hf-token"


def test_resolve_token_falls_back_to_huggingface_hub_token_env(
    publisher: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "from-hub-env")
    assert publisher._resolve_token(None) == "from-hub-env"


def test_resolve_token_exits_1_when_missing(
    publisher: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    with pytest.raises(SystemExit) as excinfo:
        publisher._resolve_token(None)
    assert excinfo.value.code == 1


# ── _validate_manifest ───────────────────────────────────────────────────────


def test_validate_manifest_returns_parsed_rskill_manifest(
    publisher: types.ModuleType, tmp_path: Path
) -> None:
    skill_dir = _write_skill_dir(tmp_path)
    manifest = publisher._validate_manifest(skill_dir)
    assert manifest.name == _FIXTURE_NAME
    assert manifest.version == "0.1.0"
    assert manifest.latency_budget.per_chunk_ms == 100.0


def test_validate_manifest_exits_1_when_yaml_missing(
    publisher: types.ModuleType, tmp_path: Path
) -> None:
    skill_dir = tmp_path / "no-manifest"
    skill_dir.mkdir()
    with pytest.raises(SystemExit) as excinfo:
        publisher._validate_manifest(skill_dir)
    assert excinfo.value.code == 1


def test_validate_manifest_exits_1_when_yaml_invalid(
    publisher: types.ModuleType, tmp_path: Path
) -> None:
    skill_dir = _write_skill_dir(tmp_path, manifest_text="name: missing-required-fields\n")
    with pytest.raises(SystemExit) as excinfo:
        publisher._validate_manifest(skill_dir)
    assert excinfo.value.code == 1


# ── main(): dry-run + error paths ───────────────────────────────────────────


def test_main_dry_run_prints_valid_and_returns(
    publisher: types.ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skill_dir = _write_skill_dir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir)])
    publisher.main()  # no --publish, no --bump-revision → dry run

    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert _FIXTURE_NAME in out
    assert "0.1.0" in out


def test_main_exits_1_when_skill_dir_does_not_exist(
    publisher: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(tmp_path / "nonexistent")])
    with pytest.raises(SystemExit) as excinfo:
        publisher.main()
    assert excinfo.value.code == 1


def test_main_exits_1_when_manifest_missing_in_real_directory(
    publisher: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skill_dir = tmp_path / "empty"
    skill_dir.mkdir()
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir)])
    with pytest.raises(SystemExit) as excinfo:
        publisher.main()
    assert excinfo.value.code == 1


# ── _publish: privacy gate (security regression guard)


OnHub = Callable[[str, PublishHub], PublishHub]


@pytest.fixture
def on_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[OnHub]:
    """Point the client at a loopback Hub with this repo in this state."""
    opened = []

    def start(repo: str, hub: PublishHub) -> PublishHub:
        context = fake_publish_hub(repo, hub)
        context.__enter__()
        opened.append(context)
        use_hub(hub.url, tmp_path / "hub", monkeypatch)
        return hub

    yield start
    close_session()
    for context in opened:
        context.__exit__(None, None, None)


def test_publish_creates_a_private_repo_by_default(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub
) -> None:
    skill_dir = _write_skill_dir(tmp_path)
    hub = on_hub(_FIXTURE_NAME, PublishHub())
    url = publisher._publish(skill_dir, publisher._validate_manifest(skill_dir), token="fake-token")
    assert url == f"{hub.url}/{_FIXTURE_NAME}"
    assert hub.created["visibility"] == "private"
    # The visibility is read back before anything is uploaded.
    assert hub.asked.index("GET info") < hub.asked.index("POST commit")


def test_publish_aborts_when_repo_reports_not_private(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub
) -> None:
    """If the API claims the repo is public, ``_publish`` MUST abort.

    Regression guard: if this stops aborting, an attacker (or a typo) could
    silently publish closed-source weights to a public repo (CLAUDE.md
    §1.9 ban on bundling closed-source weights without the license guard).
    """
    skill_dir = _write_skill_dir(tmp_path)
    hub = on_hub(_FIXTURE_NAME, PublishHub(private=False))
    with pytest.raises(SystemExit) as excinfo:
        publisher._publish(skill_dir, publisher._validate_manifest(skill_dir), token="fake-token")
    assert excinfo.value.code == 1
    assert "GET info" in hub.asked
    assert hub.commits == []


def test_publish_keeps_secret_files_off_the_hub(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub
) -> None:
    skill_dir = _write_skill_dir(tmp_path)
    (skill_dir / "eval").mkdir()
    for name in ("eval/libero.json", ".env", ".env.local", "id.key", "cert.pem", "eval/x.pyc"):
        (skill_dir / name).write_text("{}")
    hub = on_hub(_FIXTURE_NAME, PublishHub())
    publisher._publish(skill_dir, publisher._validate_manifest(skill_dir), token="fake-token")
    assert [sorted(commit) for commit in hub.commits] == [
        ["README.md", "eval/libero.json", "rskill.yaml"]
    ]


def test_publish_uses_ignore_patterns_for_secret_files(
    publisher: types.ModuleType,
) -> None:
    """The hardcoded ``_IGNORE_PATTERNS`` list must keep secrets / build artefacts off the Hub."""
    expected = {"*.pyc", "__pycache__", ".env", ".env.*", "*.key", "*.pem"}
    actual = set(publisher._IGNORE_PATTERNS)
    assert expected <= actual, f"Missing ignore patterns: {expected - actual}"


# ── --public flag (CLAUDE.md §1.9) ──────────────────────────────────────────


def test_main_public_dry_run_accepts_non_commercial_skill(
    publisher: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --public carries no licence gate: a non-commercial skill dry-runs cleanly.
    # Its licence binds at load time: a commercial deployment refuses it.
    nc_manifest = _VALID_MANIFEST_YAML.replace(
        "license: apache-2.0", "license: rlwrld_non_commercial"
    )
    skill_dir = _write_skill_dir(tmp_path, manifest_text=nc_manifest)
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir), "--public"])
    publisher.main()  # no SystemExit


def test_publish_public_creates_a_public_repo(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub
) -> None:
    skill_dir = _write_skill_dir(tmp_path)  # apache-2.0 fixture
    manifest = publisher._validate_manifest(skill_dir)
    hub = on_hub(_FIXTURE_NAME, PublishHub(private=False))
    url = publisher._publish(skill_dir, manifest, token="fake-token", public=True)
    assert url == f"{hub.url}/{_FIXTURE_NAME}"
    assert hub.created["visibility"] == "public"
    assert len(hub.commits) == 1


def test_publish_public_aborts_when_repo_reports_private(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub
) -> None:
    # --public but the (reused) repo is private → abort, never upload.
    skill_dir = _write_skill_dir(tmp_path)
    manifest = publisher._validate_manifest(skill_dir)
    hub = on_hub(_FIXTURE_NAME, PublishHub(private=True))
    with pytest.raises(SystemExit) as excinfo:
        publisher._publish(skill_dir, manifest, token="fake-token", public=True)
    assert excinfo.value.code == 1
    assert "GET info" in hub.asked
    assert hub.commits == []


# ── Doc-validation gate (CLAUDE.md §3 rSkill packaging) ─────────────────────


def test_main_dry_run_exits_1_when_readme_missing(
    publisher: types.ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dry-run must surface the missing README and exit non-zero.

    Before the doc validator landed, a manifest-valid rSkill with no README
    would print "valid" and ship undocumented.
    """
    # Manifest exists; README does NOT.
    skill_dir = _write_skill_dir(tmp_path, readme=None)
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir)])
    with pytest.raises(SystemExit) as excinfo:
        publisher.main()
    assert excinfo.value.code == 1
    out = capsys.readouterr().out
    assert "README.md is required" in out
    assert "is NOT publish-ready" in out


def test_main_publish_aborts_when_readme_missing(
    publisher: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    on_hub: OnHub,
) -> None:
    """``--publish`` must refuse upload when the README is missing — an upload
    that races past the doc validator would put an undocumented package on the Hub."""
    skill_dir = _write_skill_dir(tmp_path, readme=None)
    monkeypatch.setenv("HF_TOKEN", "fake-token-for-test")
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir), "--publish"])

    hub = on_hub(_FIXTURE_NAME, PublishHub())
    with pytest.raises(SystemExit) as excinfo:
        publisher.main()
    assert excinfo.value.code == 1
    assert hub.asked == []


def test_main_publish_aborts_when_description_is_template_default(
    publisher: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    on_hub: OnHub,
) -> None:
    """A manifest description left at the scaffold default blocks publish."""
    bad_yaml = _VALID_MANIFEST_YAML.replace(
        "description: Publisher-test rSkill fixture — picks a cube on so100.",
        (
            'description: "Scaffold template generated by ral skill new. '
            'Edit this description, the manifest fields above, and the README.md."'
        ),
    )
    skill_dir = _write_skill_dir(tmp_path, manifest_text=bad_yaml)
    monkeypatch.setenv("HF_TOKEN", "fake-token-for-test")
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir), "--publish"])

    hub = on_hub(_FIXTURE_NAME, PublishHub())
    with pytest.raises(SystemExit) as excinfo:
        publisher.main()
    assert excinfo.value.code == 1
    assert hub.asked == []


# ── Naming convention enforcement (rskill-<model>-<robot>-<task>-<quant>) ────


def test_enforce_repo_name_returns_manifest_when_compliant(
    publisher: types.ModuleType, tmp_path: Path
) -> None:
    skill_dir = _write_skill_dir(tmp_path)  # fixture name is already canonical
    manifest = publisher._validate_manifest(skill_dir)
    out = publisher._enforce_repo_name(skill_dir, manifest, fix_name=False)
    assert out.name == _FIXTURE_NAME


def test_main_dry_run_exits_1_on_noncompliant_name(
    publisher: types.ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrong name must fail the dry-run and print the suggested canonical name."""
    bad = _VALID_MANIFEST_YAML.replace(_FIXTURE_NAME, "test/rskill-wrong-name")
    skill_dir = _write_skill_dir(tmp_path, manifest_text=bad)
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir)])
    with pytest.raises(SystemExit) as excinfo:
        publisher.main()
    assert excinfo.value.code == 1
    out = capsys.readouterr().out
    # The suggested name (derived from the manifest) is surfaced to the author.
    assert "test/rskill-smolvla-so100-" in out


def test_fix_name_rewrites_manifest_to_canonical(
    publisher: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--fix-name`` rewrites the on-disk name to a canonical one."""
    from openral_core import repo_name_is_canonical
    from openral_core.schemas import RSkillManifest

    bad = _VALID_MANIFEST_YAML.replace(_FIXTURE_NAME, "test/rskill-wrong-name")
    skill_dir = _write_skill_dir(tmp_path, manifest_text=bad)
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir), "--fix-name"])
    publisher.main()  # dry-run + --fix-name → rewrites, then reports valid

    rewritten = RSkillManifest.from_yaml(str(skill_dir / "rskill.yaml"))
    assert repo_name_is_canonical(rewritten.name, kind="vla")
    assert rewritten.name.startswith("test/rskill-smolvla-so100-")
    # Only the top-level name changed; other content is intact.
    assert "model_family: smolvla" in (skill_dir / "rskill.yaml").read_text()


def test_enforce_repo_name_enforces_detector_kind(
    publisher: types.ModuleType, tmp_path: Path
) -> None:
    """Non-VLA kinds are NOT exempt: a non-canonical detector name hard-fails."""
    from openral_core.schemas import RSkillManifest

    # Force a deliberately non-canonical (hyphenated) name so the check fires
    # regardless of the fixture's current on-disk name.
    detector_yaml = str(_REPO_ROOT / "rskills" / "rtdetr-coco-r18" / "rskill.yaml")
    manifest = RSkillManifest.from_yaml(detector_yaml).model_copy(
        update={"name": "OpenRAL/rskill-rtdetr-coco-r18"}
    )
    with pytest.raises(SystemExit) as excinfo:
        publisher._enforce_repo_name(tmp_path, manifest, fix_name=False)
    assert excinfo.value.code == 1


def test_enforce_repo_name_accepts_canonical_playbook(
    publisher: types.ModuleType, tmp_path: Path
) -> None:
    """A playbook using the rskill-playbook-<name> grammar passes unchanged."""
    from openral_core.schemas import RSkillManifest

    playbook_yaml = str(_REPO_ROOT / "rskills" / "find-object" / "rskill.yaml")
    manifest = RSkillManifest.from_yaml(playbook_yaml).model_copy(
        update={"name": "OpenRAL/rskill-playbook-find_object"}
    )
    out = publisher._enforce_repo_name(tmp_path, manifest, fix_name=False)
    assert out.name == "OpenRAL/rskill-playbook-find_object"


# ── --gated (premium rSkills behind HF manual access approval) ──────────────


def test_main_gated_dry_run_accepts_non_commercial_skill(
    publisher: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --gated carries no licence gate either: it is never more exposed than --public.
    text = _VALID_MANIFEST_YAML.replace("license: apache-2.0", "license: permissive_research")
    skill_dir = _write_skill_dir(tmp_path, manifest_text=text)
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir), "--gated"])
    publisher.main()  # no SystemExit


def test_gated_and_public_are_mutually_exclusive(
    publisher: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill_dir = _write_skill_dir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir), "--public", "--gated"])
    with pytest.raises(SystemExit) as excinfo:
        publisher.main()
    assert excinfo.value.code == 2  # argparse usage error


def _gated_publish(publisher: types.ModuleType, tmp_path: Path) -> None:
    skill_dir = _write_skill_dir(tmp_path)
    manifest = publisher._validate_manifest(skill_dir)
    publisher._publish(skill_dir, manifest, token="fake-token", gated=True)


def test_publish_gated_sets_manual_gate_before_any_upload(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub
) -> None:
    hub = on_hub(_FIXTURE_NAME, PublishHub(private=False, files={".gitattributes": b""}))
    _gated_publish(publisher, tmp_path)
    assert hub.created["visibility"] == "public"
    assert hub.gated == "manual"
    assert hub.asked[:4] == ["POST /api/repos/create", "GET info", "PUT settings", "GET info"]
    assert "POST commit" in hub.asked[4:]


def test_publish_gated_republish_to_manual_repo_skips_settings_call(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub
) -> None:
    published = {"rskill.yaml": b"", "README.md": b""}
    hub = on_hub(_FIXTURE_NAME, PublishHub(private=False, gated="manual", files=published))
    _gated_publish(publisher, tmp_path)
    assert "PUT settings" not in hub.asked
    assert len(hub.commits) == 1


@pytest.mark.parametrize(
    ("state", "settings_called"),
    [
        # verification: the Hub did not apply manual gating
        (PublishHub(private=False, gating_ignored=True), True),
        # an existing PRIVATE repo is refused, never changed
        (PublishHub(private=True), False),
        # an existing ungated repo that already holds files is refused, never changed
        (PublishHub(private=False, files={"model.safetensors": b""}), False),
    ],
    ids=["gate-not-applied", "existing-private", "existing-ungated-with-files"],
)
def test_publish_gated_aborts_without_uploading(
    publisher: types.ModuleType,
    tmp_path: Path,
    on_hub: OnHub,
    state: PublishHub,
    settings_called: bool,
) -> None:
    hub = on_hub(_FIXTURE_NAME, state)
    with pytest.raises(SystemExit) as excinfo:
        _gated_publish(publisher, tmp_path)
    assert excinfo.value.code == 1
    assert ("PUT settings" in hub.asked) is settings_called
    assert hub.commits == []


#: The sentence section 3.1 of the Gemma terms requires, word for word.
_GEMMA_SENTENCE = (
    b"Gemma is provided under and subject to the Gemma Terms of Use found at "
    b"ai.google.dev/gemma/terms"
)


_NOTICE_WITH = b"Ours. " + _GEMMA_SENTENCE + b".\n"


def _published_files(
    publisher: types.ModuleType, skill_dir: Path, on_hub: OnHub
) -> dict[str, bytes]:
    """Publish ``skill_dir``; the files of the one commit it makes."""
    manifest = publisher._validate_manifest(skill_dir)
    hub = on_hub(manifest.name, PublishHub())
    publisher._publish(skill_dir, manifest, "hf_test")
    (commit,) = hub.commits
    return commit


def test_publish_sends_the_gemma_terms_and_notice_in_the_package_commit(
    publisher: types.ModuleType, on_hub: OnHub
) -> None:
    files = _published_files(publisher, _REPO_ROOT / "rskills" / "pi05-libero-int8", on_hub)
    assert set(files) >= {"LICENSE_GEMMA.txt", "Notice.txt", "README.md", "rskill.yaml"}
    assert _GEMMA_SENTENCE in files["Notice.txt"]
    assert b"Section 3: DISTRIBUTION AND RESTRICTIONS" in files["LICENSE_GEMMA.txt"]
    card = files["README.md"].decode()
    assert "\nlicense: gemma\n" in card and "license_name" not in card


def test_a_failed_publish_leaves_the_published_package_as_it_was(
    publisher: types.ModuleType, on_hub: OnHub
) -> None:
    skill_dir = _REPO_ROOT / "rskills" / "pi05-libero-int8"
    manifest = publisher._validate_manifest(skill_dir)
    published = {"Notice.txt": b"notice of the last version", "rskill.yaml": b"last version"}
    hub = on_hub(manifest.name, PublishHub(files=dict(published), refused_file="rskill.yaml"))
    with pytest.raises(SystemExit):
        publisher._publish(skill_dir, manifest, "hf_test")
    assert "POST commit" in hub.asked
    assert hub.files == published


@pytest.mark.parametrize(
    ("notice", "completed"),
    [
        (b"Our own notice.\n", True),
        (b"Ours. " + _GEMMA_SENTENCE.replace(b" subject", b"\nsubject") + b".", False),
        (b"Ours. " + _GEMMA_SENTENCE.replace(b"ai.google.dev/gemma", b"gemma.ai/resources"), False),
    ],
    ids=["without-the-sentence", "with-it", "with-the-2026-wording"],
)
def test_publish_completes_an_authors_notice_that_lacks_the_gemma_sentence(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub, notice: bytes, completed: bool
) -> None:
    text = _VALID_MANIFEST_YAML.replace("license: apache-2.0", "license: gemma")
    skill_dir = _write_skill_dir(tmp_path, manifest_text=text)
    (skill_dir / "Notice.txt").write_bytes(notice)
    published = _published_files(publisher, skill_dir, on_hub)["Notice.txt"]
    assert published.startswith(notice.strip())  # the author's text stays, first
    assert (published != notice) is completed
    assert (_GEMMA_SENTENCE in published) or not completed


@pytest.mark.parametrize(
    ("notice", "after"),
    [
        (_NOTICE_WITH, _NOTICE_WITH),
        (b"Our own notice.\n", b"Our own notice."),
    ],
    ids=["with-the-sentence", "without-it"],
)
def test_a_republish_keeps_the_notice_the_hub_repo_already_has(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub, notice: bytes, after: bytes
) -> None:
    """The folder has no notice; the bundled one replaced what the author had published."""
    text = _VALID_MANIFEST_YAML.replace("license: apache-2.0", "license: gemma")
    skill_dir = _write_skill_dir(tmp_path, manifest_text=text)
    manifest = publisher._validate_manifest(skill_dir)
    before = {"Notice.txt": notice, "LICENSE_GEMMA.txt": b"their copy of the terms"}
    hub = on_hub(manifest.name, PublishHub(files=dict(before)))
    publisher._publish(skill_dir, manifest, "hf_test")
    assert hub.files["Notice.txt"].startswith(after)
    assert _GEMMA_SENTENCE in hub.files["Notice.txt"]
    assert (hub.files["Notice.txt"] == notice) is (after == notice)
    assert hub.files["LICENSE_GEMMA.txt"] == before["LICENSE_GEMMA.txt"]


def test_a_notice_from_the_cache_does_not_stand_in_for_the_one_on_the_hub(on_hub: OnHub) -> None:
    """``hf_hub_download`` answers with the cached copy when the Hub fails: an older notice."""
    from huggingface_hub import HfApi, hf_hub_download
    from openral_cli._hf_publish import published_file

    hub = on_hub(_FIXTURE_NAME, PublishHub(files={"Notice.txt": b"an old notice"}))
    hf_hub_download(_FIXTURE_NAME, "Notice.txt")
    hub.files["Notice.txt"] = b"a newer notice"
    assert published_file(HfApi(), _FIXTURE_NAME, "Notice.txt") == b"a newer notice"
    assert published_file(HfApi(), _FIXTURE_NAME, "LICENSE_GEMMA.txt") is None
    hub.failing = True
    with pytest.raises(OSError):
        published_file(HfApi(), _FIXTURE_NAME, "Notice.txt")


def test_a_publish_keeps_the_notice_someone_else_pushed_meanwhile(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub
) -> None:
    """The notice was read, then replaced on the Hub: the upload put the old text back."""
    text = _VALID_MANIFEST_YAML.replace("license: apache-2.0", "license: gemma")
    skill_dir = _write_skill_dir(tmp_path, manifest_text=text)
    manifest = publisher._validate_manifest(skill_dir)
    before = {"Notice.txt": _NOTICE_WITH, "LICENSE_GEMMA.txt": b"their copy"}
    newer = {"Notice.txt": b"the notice of a co-author"}
    hub = on_hub(manifest.name, PublishHub(files=before, pushed_before_a_commit=newer))
    publisher._publish(skill_dir, manifest, "hf_test")
    assert hub.asked.count("POST commit") == 2  # the first one was refused
    # The notice the first choice relied on is gone, so the second one adds ours below.
    assert hub.files["Notice.txt"].startswith(newer["Notice.txt"])
    assert b"Gemma" in hub.files["Notice.txt"]
    assert hub.files["LICENSE_GEMMA.txt"] == b"their copy"


@pytest.mark.parametrize("own", [None, b"the notice of the source"])
def test_a_quantized_pack_keeps_the_notice_someone_else_pushed_meanwhile(
    tmp_path: Path, on_hub: OnHub, own: bytes | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    from tools.quantize_rskill import _upload

    (tmp_path / "README.md").write_text("---\nlicense: gemma\n---\n")
    if own is not None:
        (tmp_path / "Notice.txt").write_bytes(own)
    newer = {"Notice.txt": b"the notice of a co-author"}
    before = {"Notice.txt": b"an old notice", "LICENSE_GEMMA.txt": b"their copy"}
    hub = on_hub(_FIXTURE_NAME, PublishHub(files=before, pushed_before_a_commit=newer))
    _upload(tmp_path, _FIXTURE_NAME, token="hf_test", scheme="nf4")
    assert hub.asked.count("POST commit") == 2
    ours = _REPO_ROOT / "python" / "cli" / "src" / "openral_cli" / "licenses" / "Notice.txt"
    theirs = own or newer["Notice.txt"]
    assert hub.files["Notice.txt"] == theirs + b"\n\n" + ours.read_bytes()  # once


def test_a_repo_that_changes_during_every_attempt_is_not_overwritten(on_hub: OnHub) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import HfHubHTTPError
    from openral_cli._hf_publish import commit_on_head, head_commit

    hub = on_hub(_FIXTURE_NAME, PublishHub(files={"Notice.txt": b"theirs"}))
    assert head_commit(HfApi(), "openral/no-such-repo") is None
    parents = []

    def commit(parent: str | None) -> None:
        parents.append(parent)
        hub.head = str(len(parents)) * 40
        HfApi(token="hf_test").create_commit(
            _FIXTURE_NAME,
            [CommitOperationAdd("Notice.txt", b"ours")],
            commit_message="ours",
            parent_commit=parent,
        )

    with pytest.raises(HfHubHTTPError, match="412"):
        commit_on_head(HfApi(), _FIXTURE_NAME, commit)
    assert parents == ["0" * 40, "1" * 40, "2" * 40]
    assert hub.files == {"Notice.txt": b"theirs"}


def test_publish_adds_no_license_files_for_other_licenses(
    publisher: types.ModuleType, on_hub: OnHub
) -> None:
    files = _published_files(publisher, _REPO_ROOT / "rskills" / "act-aloha", on_hub)
    assert not {"LICENSE_GEMMA.txt", "Notice.txt"} & set(files)


def test_publishing_llama2_weights_says_which_license_files_are_missing(
    publisher: types.ModuleType, events_of: Any, on_hub: OnHub
) -> None:
    """Meta's agreement and notice are not in this repo, so the author has to add them."""
    events = events_of("openral_cli._hf_publish.log")
    _published_files(publisher, _REPO_ROOT / "rskills" / "openvla-oft-simpler-widowx-nf4", on_hub)
    assert [(e["event"], e["license"]) for e in events] == [
        ("hf_publish.license_files_needed", "llama2")
    ]
