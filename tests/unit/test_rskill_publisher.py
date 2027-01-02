"""Tests for ``tools/rskill_publisher.py``.

The publisher is a CLI script with no Python package wrapper; imported via
``importlib`` from its file path so the test exercises exactly the script
users invoke with ``uv run python tools/rskill_publisher.py``.

The real ``huggingface_hub`` client talks to a loopback Hub
(``fakes/fake_publish_hub.py``), the network-boundary double of CLAUDE.md §1.11.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from huggingface_hub import close_session
from openral_cli._hf_publish import only_these_files, publishable_files
from openral_core.exceptions import ROSConfigError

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


_SECRET_NAMES = (
    *(".env", ".env.local", ".envrc", ".ENV", "id.key", "cert.pem", "CERT.PEM", "id_ed25519"),
    *(".netrc", ".git-credentials", "credentials.json", "token", "hub.token", "stored_tokens"),
    *(".git/config", ".venv/bin/activate", ".ssh/known_hosts", ".cache/huggingface/token"),
    *("__pycache__/x.pyc", ".ruff_cache/x", ".pytest_cache/x"),
    # any case
    *(".Env", ".Env.Local", "Id.Key", "Cert.Pem", "Credentials.JSON", ".Netrc", ".Git/HEAD"),
    # near names, backups and editors' copies
    *(".env-local", ".env_prod", ".env~", ".env ", ".env\n", "prod.env", "prod.env.bak"),
    *("id_rsa.bak", "id_rsa.pub", "id_ed25519_sk", "x.key.bak", "x (1).key", ".git-credentials~"),
    *(".hf_token", ".token.old", "terraform.tfstate", ".dockercfg", "prod.env.local"),
    *(".id_rsa.swp", ".credentials.json.swp", "#id_rsa#", ".token.swp", "..env.swp"),
    *("#.netrc#", ".#.netrc", "#.env.production#", "#.pypirc#", ".#.pgpass"),
    *(".netrc-bak", ".pypirc_old", ".npmrc-backup", ".pgpass.orig-old", "Copy of .netrc"),
    *(".netrc (copy)", "kaggle - Copy.json", "kaggle - Copy (2).json", "kaggle_old.json.bak"),
    *("Copy of token", "kaggle (copy).json", "Copy of Copy of .netrc"),
    # other tools' logins, histories and folders
    *(".config/gcloud/x.json", "application_default_credentials.json"),
    *("service_account.json", "service-account-1.json", "kaggle.json", ".pgpass", ".htpasswd"),
    *(".s3cfg", ".boto", ".bash_history", ".aws/config", ".tox/x", ".svn/x", ".hg/x", ".idea/x"),
    *("wandb/x", "env/pyvenv.cfg", "env/lib/x.py"),
    # other forms of a key
    *("server.pem.txt", "server.KEY.txt", "server.der", "backup.gpg", "secring.gpg"),
)


@pytest.mark.parametrize("folder", ["", "eval", "eval/runs/one"])
def test_publish_keeps_secret_files_off_the_hub_at_any_depth(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub, folder: str
) -> None:
    """The patterns matched at the package root only: ``eval/.env`` was published."""
    skill_dir = _write_skill_dir(tmp_path)
    # A tokenizer's own files and Git's attributes are part of a package.
    kept = (
        *("eval/libero.json", "tokenizer.json", "added_tokens.json", "tokens.txt"),
        *("special_tokens_map.json", "hf_tokenizer.json", ".gitattributes", "Dockerfile"),
        *(".github/x.yml", "norm_stats/token/stats.json", "environment.yaml", "keys.json"),
    )
    for name in (*kept, *(f"{folder}/{secret}".lstrip("/") for secret in _SECRET_NAMES)):
        path = skill_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    hub = on_hub(_FIXTURE_NAME, PublishHub())
    publisher._publish(skill_dir, publisher._validate_manifest(skill_dir), token="fake-token")
    assert [sorted(commit) for commit in hub.commits] == [
        sorted(("README.md", "rskill.yaml", *kept))
    ]


@pytest.mark.parametrize("link", ["eval/notes.txt", "README.md", "Notice.txt", "assets", "gone"])
def test_publish_refuses_a_link_that_leads_out_of_the_package(
    publisher: types.ModuleType,
    tmp_path: Path,
    on_hub: OnHub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    link: str,
) -> None:
    """The content of the file outside was published, also through the card and the notice."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_text("not for the hub")
    skill_dir = _write_skill_dir(
        tmp_path,
        manifest_text=_VALID_MANIFEST_YAML.replace("license: apache-2.0", "license: gemma"),
    )
    path = skill_dir / link
    path.parent.mkdir(exist_ok=True)
    path.unlink(missing_ok=True)
    path.symlink_to({"assets": outside, "gone": outside / "gone"}.get(link, outside / "file"))
    hub = on_hub(_FIXTURE_NAME, PublishHub())

    for flags in ([], ["--publish", "--token", "fake-token"]):
        monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir), *flags])
        with pytest.raises(SystemExit) as refused:
            publisher.main()
        assert refused.value.code == 1
        printed = " ".join(capsys.readouterr().out.split())
        assert f"{link!r} is a link that leads out of the package" in printed
    assert hub.asked == []

    # And right before the upload: a link can be put there after the first look.
    with pytest.raises(SystemExit):
        publisher._publish(skill_dir, publisher._validate_manifest(skill_dir), token="fake-token")
    assert hub.commits == []


def test_the_user_sees_what_is_left_out(
    publisher: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dropped file was at most an info log line, a linked folder not even that."""
    skill_dir = _write_skill_dir(tmp_path)
    for name in ("real/a.json", "eval/token", ".venv/bin/python"):
        (skill_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (skill_dir / name).write_text("{}")
    (skill_dir / "linked").symlink_to("real")
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir)])
    publisher.main()
    printed = capsys.readouterr().out
    listed = printed[printed.index("Not uploaded") :].splitlines()[1:4]
    assert [line.strip() for line in listed] == ["'.venv/'", "'eval/token'", "'linked/'"]


@pytest.mark.parametrize("secret", [".Env", "eval/Token", ".git/config", "env/lib/x"])
def test_publish_refuses_a_link_to_a_left_out_file(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub, secret: str
) -> None:
    skill_dir = _write_skill_dir(tmp_path)
    (skill_dir / secret).parent.mkdir(parents=True, exist_ok=True)
    (skill_dir / secret).write_text("KEY=x")
    if secret.startswith("env/"):
        (skill_dir / "env" / "pyvenv.cfg").write_text("")
    (skill_dir / "settings.txt").symlink_to(secret)
    hub = on_hub(_FIXTURE_NAME, PublishHub())
    with pytest.raises(SystemExit):
        publisher._publish(skill_dir, publisher._validate_manifest(skill_dir), token="fake-token")
    assert hub.commits == []


def test_every_in_tree_rskill_is_published_whole() -> None:
    """The names, and the look into the files, must not hit a normal package."""
    packages = sorted(path.parent for path in (_REPO_ROOT / "rskills").glob("*/rskill.yaml"))
    assert len(packages) > 50
    for package in packages:
        tracked = subprocess.run(
            ["git", "-C", str(package), "ls-files", "-z", "."],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split("\0")
        uploaded, left_out, _ = publishable_files(package)
        assert set(filter(None, tracked)) <= set(uploaded), (package.name, left_out)


#: Made-up values in the form of real ones, put together here so that no scanner takes this
#: file for a leak.
_BODY = "aB3dE5gH7jK9mN1pQ3sT5vW7xY9zA2cD4eF6"
_SECRET_TEXTS = {
    "a private key": "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
    "a Hugging Face token": "token: hf" + f"_{_BODY[:34]}",
    "an AWS access key": "AKI" + "A" + _BODY[:16].upper(),
    "a GitHub token": "gh" + f"p_{_BODY}",
}


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
@pytest.mark.parametrize("kind", _SECRET_TEXTS)
def test_a_text_file_that_holds_a_key_or_token_is_refused_without_showing_it(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub, kind: str, encoding: str
) -> None:
    skill_dir = _write_skill_dir(tmp_path)
    (skill_dir / "notes.md").write_text(f"# run\n{_SECRET_TEXTS[kind]}\n", encoding=encoding)
    hub = on_hub(_FIXTURE_NAME, PublishHub())
    manifest = publisher._validate_manifest(skill_dir)
    with pytest.raises(ROSConfigError) as caught:
        publishable_files(skill_dir)
    assert "'notes.md'" in str(caught.value) and kind in str(caught.value)
    assert _BODY[:16].lower() not in str(caught.value).lower()
    with pytest.raises(SystemExit):
        publisher._publish(skill_dir, manifest, token="fake-token")
    assert hub.commits == []


@pytest.mark.parametrize("before", ["", "TOKEN_", "_", "=", "https://user:"])
@pytest.mark.parametrize("kind", [kind for kind in _SECRET_TEXTS if kind != "a private key"])
def test_a_token_is_found_whatever_it_is_written_after(
    tmp_path: Path, kind: str, before: str
) -> None:
    """An underscore before it counted as part of a word, so ``TOKEN_hf_...`` was uploaded."""
    token = _SECRET_TEXTS[kind].removeprefix("token: ")
    (tmp_path / "run.sh").write_text(f"export X={before}{token}_old\n")
    with pytest.raises(ROSConfigError, match=kind):
        publishable_files(tmp_path)


@pytest.mark.parametrize(
    "before",
    [
        "\\n",
        "\\t",
        "\\r",
        "\x1b[32m",
        "\\u001b[0m",
        "\x1b[K",
        "\\x1b[1;32m",
        "%3D",
        "\\u003d",
        "\\x3d",
        "\x1b[38;2;230;219;116;48;2;39;40;34m",
        "\\u001b[38;2;255;128;128m",
        "\\u001b[1;38;2;255;255;255;48;2;255;255;255m",
    ],
)
@pytest.mark.parametrize("kind", [kind for kind in _SECRET_TEXTS if kind != "a private key"])
def test_a_token_is_found_after_an_escape_that_ends_in_a_letter_or_digit(
    tmp_path: Path, kind: str, before: str
) -> None:
    """A log line in JSON, a coloured terminal line or a URL: ``\\nhf_...`` was uploaded."""
    token = _SECRET_TEXTS[kind].removeprefix("token: ")
    (tmp_path / "log.json").write_text(f"x{before}{token} ")
    with pytest.raises(ROSConfigError, match=kind):
        publishable_files(tmp_path)


@pytest.mark.parametrize(
    "start",
    [
        *("hf_" + "oauth_", "hf_" + "jwt_eyJ.", "sk-" + "ant-api03-", "sk-" + "or-v1-"),
        *("sk-" + "proj-", "nv" + "api-", "AI" + "za", "gl" + "pat-", "sk-" + "svcacct-"),
        *("sk-" + "admin-", "sk-" + "ant-admin01-"),
    ],
)
def test_the_logins_and_api_keys_of_other_services_are_refused(tmp_path: Path, start: str) -> None:
    text = tmp_path / "notes.md"
    text.write_text(f"{start}{_BODY[:12]}-{_BODY[12:34]}")
    with pytest.raises(ROSConfigError, match=r"a Hugging Face token|an API key"):
        publishable_files(tmp_path)
    # The version is not part of the random text: this is a placeholder.
    text.write_text(f"{start.removesuffix('eyJ.')}{'x' * 40}")
    assert publishable_files(tmp_path)[0] == ["notes.md"]


def test_the_older_openai_key_is_refused_and_a_word_that_ends_in_sk_is_not(tmp_path: Path) -> None:
    text = tmp_path / "notes.md"
    text.write_text("disk-or-shelf-with-many-things-on-top-of-it task-proj-1")
    assert publishable_files(tmp_path)[0] == ["notes.md"]
    text.write_text("sk-" + _BODY[:20] + "T3Blbk" + "FJ" + _BODY[:20])
    with pytest.raises(ROSConfigError, match="an API key"):
        publishable_files(tmp_path)


def test_a_real_token_after_a_placeholder_is_found(tmp_path: Path) -> None:
    token = _SECRET_TEXTS["a Hugging Face token"].removeprefix("token: ")
    (tmp_path / "notes.md").write_text(f"hf_{'x' * 34} xhf_{'y' * 34} {token}")
    with pytest.raises(ROSConfigError, match="a Hugging Face token"):
        publishable_files(tmp_path)


def test_a_file_full_of_beginnings_is_searched_in_seconds(tmp_path: Path) -> None:
    """Every beginning was followed to the end of the file: 2 s for 40 KB, minutes for this."""
    token = _SECRET_TEXTS["a Hugging Face token"].removeprefix("token: ")
    (tmp_path / "log.txt").write_text("xghp_" * 60_000 + " " + token)
    start = time.perf_counter()
    with pytest.raises(ROSConfigError, match="a Hugging Face token"):
        publishable_files(tmp_path)
    assert time.perf_counter() - start < 20.0


def test_a_file_that_disappears_after_the_check_is_an_error(tmp_path: Path) -> None:
    """The upload passes over a link to nothing, so the package was published without it."""
    for name in ("a.json", "b.json"):
        (tmp_path / name).write_text("{}")
    with (
        pytest.raises(ROSConfigError, match=r"\['gone.json'\]. Nothing was uploaded"),
        only_these_files(tmp_path, ["a.json", "gone.json"]),
    ):
        pytest.fail("the upload must not start")
    with (
        pytest.raises(ROSConfigError, match=r"\['b.json'\]. The upload may lack them"),
        only_these_files(tmp_path, ["a.json", "b.json"]),
    ):
        (tmp_path / "b.json").rename(tmp_path / "b.json.tmp")


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be", "nul-first"])
@pytest.mark.parametrize("kind", _SECRET_TEXTS)
def test_a_nul_byte_does_not_end_the_search(tmp_path: Path, kind: str, encoding: str) -> None:
    text = _SECRET_TEXTS[kind]
    content = b"\0 " + text.encode() if encoding == "nul-first" else text.encode(encoding)
    (tmp_path / "state.dat").write_bytes(content)
    with pytest.raises(ROSConfigError, match=kind):
        publishable_files(tmp_path)


@pytest.mark.parametrize(
    "name",
    [
        *("api-key.txt", "openai_api_key.txt", "anthropic_api_key", "secrets_prod.yaml"),
        *("my-secrets.yaml", "aws_credentials", "aws-credentials.json", "credentials-prod.json"),
        *("db_password.txt", "secret_key", "env.txt", "token-prod.json", "hf.token.txt"),
        *("hf_token.txt", "token.json", "tokenizer_api_key.json", "api_key.txt.bak"),
        *("client_secret_1.json", "clientSecret.json", "myApiKey.cfg", "HFToken.ini", "APIKey"),
        *("accessKeys.csv", "private-key.log", "passwd", "token - Copy.txt"),
        *("passwords/a.txt", "api_keys/b/a", "my_secrets/a.json", "credentials/default.toml"),
        *("auth_tokens.json", "access_tokens.json", "oauth_refresh_tokens.json", "authTokens.json"),
        *("hf_tokens.json", "github_tokens.txt", "access_token_list.json", "accessTokens/a.json"),
        *("clientSecrets/prod.json", "dbCredentials/a.yaml", "eval/myApiKeys/b/a.txt"),
    ],
)
def test_a_doubtful_name_stops_the_upload_and_is_named(tmp_path: Path, name: str) -> None:
    """Left out, it could be a file the package needs; uploaded, it could be a secret."""
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    with pytest.raises(ROSConfigError, match="rename one that is harmless") as caught:
        publishable_files(tmp_path)
    assert repr(name) in str(caught.value)


@pytest.mark.parametrize(
    "name",
    [
        *("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokens.txt"),
        *("tokens.json", "bpe_tokens.txt", "stop_tokens.txt", "token_list.json"),
        *("added_tokens.json", "token2id.json", "token_to_id.json", "id2token.json"),
        *("image_token/a.json", "mask_token.safetensors", "token_embedding.npy"),
        *("secretary.json", "env.yaml", "credentials.py", "api_key.py", "password_free.md"),
        *("secret_door.stl", "secrets/scene.mp4", "token.data", "access_token_encoder.bin"),
        *("videos/observation.images.env/chunk-000/file-000.mp4", "x.key/a.json", "a.pem/a.json"),
        *("videos/observation.images.access_keypad/0.json", "id_rsa_box/mesh.obj"),
        *("observation.images.env.mp4", "environment.yaml"),
        *("config_old.json", "model_copy.safetensors", "config - Copy.json", "Copy of README.md"),
        *("rskill (copy).yaml", "scene-backup.xml", "_old.json", "old", "copy_of_scene/a.json"),
        *("tokenizer/a.json", "specialTokens/a.json", "hfTokenizer/vocab.txt"),
    ],
)
def test_a_packages_own_files_are_published(tmp_path: Path, name: str) -> None:
    """A camera called ``env`` was taken for a file of secrets, and ``credentials.py`` dropped."""
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    assert publishable_files(tmp_path) == ([name], [], [])


def test_a_link_that_leads_to_itself_is_refused(tmp_path: Path) -> None:
    (tmp_path / "loop").symlink_to("loop")
    with pytest.raises(ROSConfigError, match="loop"):
        publishable_files(tmp_path)


def test_the_user_is_told_which_files_were_too_large_to_search(
    publisher: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    skill_dir = _write_skill_dir(tmp_path)
    (skill_dir / "run.log").write_text("step\n" * 300_000)
    (skill_dir / "model.safetensors").write_bytes(b"\x08" + b"\0" * 1_500_000)
    (skill_dir / "windows.log").write_text("step\n" * 300_000, encoding="utf-16")
    # Neither text nor a known format: it was not searched, and nobody was told.
    (skill_dir / "state.dat").write_bytes(b"\0\0\0" + b"step\n" * 300_000)
    (skill_dir / ".env").write_text("KEY=x")
    monkeypatch.setattr(sys, "argv", ["rskill_publisher", str(skill_dir)])
    publisher.main()
    printed = capsys.readouterr().out
    assert "published before stays on the Hub: replace the secret" in printed
    assert (
        "too large to be searched for keys and tokens (weights and media not listed):\n"
        "  'run.log'\n  'state.dat'\n  'windows.log'\n" in printed
    )
    assert "'model.safetensors'" not in printed


def test_a_public_key_is_published_and_a_private_one_refused(tmp_path: Path) -> None:
    """Both are ``.asc`` files, so the content decides."""
    key = tmp_path / "release.asc"
    key.write_text("-----BEGIN PGP PUBLIC KEY BLOCK-----\n")
    assert publishable_files(tmp_path)[0] == ["release.asc"]
    key.write_text("-----BEGIN PGP " + "PRIVATE KEY BLOCK-----\n")
    with pytest.raises(ROSConfigError, match="a private key"):
        publishable_files(tmp_path)


def test_placeholders_and_the_packages_of_this_repo_hold_no_secrets(tmp_path: Path) -> None:
    shown = ["hf_" + "x" * 34, "AKIAIOSFODNN7EXAMPLE", "ghp_" + "*" * 36, "BEGIN PUBLIC KEY"]
    (tmp_path / "README.md").write_text("\n".join(shown))
    assert publishable_files(tmp_path)[0] == ["README.md"]
    # A commit or a SHA-256 after such a name is no token; one more character makes it one.
    for digest in ("7152f13e" * 5, "7152f13e" * 8):
        (tmp_path / "README.md").write_text(f"rev_hf_{digest}\nhf_{digest}")
        assert publishable_files(tmp_path)[0] == ["README.md"]
        (tmp_path / "README.md").write_text(f"rev_hf_{digest}Z")
        with pytest.raises(ROSConfigError, match="a Hugging Face token"):
            publishable_files(tmp_path)
    packages = sorted(path.parent for path in (_REPO_ROOT / "rskills").glob("*/rskill.yaml"))
    assert len(packages) >= 60
    for package in packages:
        assert "rskill.yaml" in publishable_files(package)[0]


def test_publish_follows_a_link_inside_the_package_but_not_to_a_secret(
    publisher: types.ModuleType, tmp_path: Path, on_hub: OnHub
) -> None:
    skill_dir = _write_skill_dir(tmp_path)
    (skill_dir / "a.json").write_text("{}")
    (skill_dir / "b.json").symlink_to("a.json")
    manifest = publisher._validate_manifest(skill_dir)
    hub = on_hub(_FIXTURE_NAME, PublishHub())
    publisher._publish(skill_dir, manifest, token="fake-token")
    assert hub.commits[0]["b.json"] == b"{}"

    (skill_dir / ".env").write_text("KEY=x")
    (skill_dir / "settings.txt").symlink_to(".env")
    with pytest.raises(SystemExit):
        publisher._publish(skill_dir, manifest, token="fake-token")
    assert len(hub.commits) == 1


def test_the_quantizer_uploads_no_secrets_and_no_linked_outside_file(
    tmp_path: Path, on_hub: OnHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It uploaded the whole output folder: no pattern at all, and links followed."""
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "quantize_rskill_upload", _REPO_ROOT / "tools" / "quantize_rskill.py"
    )
    assert spec is not None and spec.loader is not None
    quantizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quantizer)
    out_dir, outside = tmp_path / "pack", tmp_path / "outside.txt"
    (out_dir / "eval").mkdir(parents=True)
    outside.write_text("not for the hub")
    for name in ("config.json", "weights [a].json", ".env", "eval/.Env", "eval/Token", ".Git/x"):
        (out_dir / name).parent.mkdir(exist_ok=True)
        (out_dir / name).write_text("{}")
    hub = on_hub(_FIXTURE_NAME, PublishHub())
    quantizer._upload(out_dir, _FIXTURE_NAME, token="fake-token", scheme="nf4")
    assert [sorted(commit) for commit in hub.commits] == [["config.json", "weights [a].json"]]

    def scan_then_a_new_file(folder: Path) -> object:
        found = publishable_files(folder)
        (folder / "late.json").write_text("{}")
        return found

    # The upload lists the folder again: a file that came after the check went up unchecked.
    monkeypatch.setattr(quantizer, "publishable_files", scan_then_a_new_file)
    quantizer._upload(out_dir, _FIXTURE_NAME, token="fake-token", scheme="nf4")
    assert sorted(hub.commits[1]) == ["config.json", "weights [a].json"]

    (out_dir / "eval" / "notes.txt").symlink_to(outside)
    with pytest.raises(ROSConfigError, match=r"eval/notes\.txt.*out of the package"):
        quantizer._upload(out_dir, _FIXTURE_NAME, token="fake-token", scheme="nf4")
    assert len(hub.commits) == 2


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


def test_a_quantized_pack_is_as_it_was_after_any_failed_upload(
    tmp_path: Path, on_hub: OnHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Our notice stayed in the kept pack, and a later upload took it for the author's."""
    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    from tools import quantize_rskill

    (tmp_path / "README.md").write_text("---\nlicense: gemma\n---\n")
    (tmp_path / "config.json").write_text("{}")

    def check_then_lose_a_file(folder: Path) -> object:
        found = publishable_files(folder)
        (folder / "config.json").unlink()
        return found

    monkeypatch.setattr(quantize_rskill, "publishable_files", check_then_lose_a_file)
    hub = on_hub(_FIXTURE_NAME, PublishHub())
    with pytest.raises(ROSConfigError, match="Nothing was uploaded"):
        quantize_rskill._upload(tmp_path, _FIXTURE_NAME, token="hf_test", scheme="nf4")
    assert hub.commits == []
    assert [path.name for path in tmp_path.iterdir()] == ["README.md"]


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
