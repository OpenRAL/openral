"""A load opens the checkpoint the Pro 8-bit rule checked: the same repo, the same commit.

The Hub client is the real one on a loopback Hub, whose ``main`` moves to a second commit as
soon as the check has read the file list. The checkpoints hold no loadable model, so each load
stops at the config; which commit it asked for is what counts.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
import yaml
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from openral_core import VLASpec
from openral_core.exceptions import ROSConfigError, ROSRuntimeError
from openral_rskill import (
    local_snapshot_dir,
    quantization_gate,
    require_vlm_processor_files,
)
from openral_rskill.loader import load_rskill_manifest, rSkill
from openral_rskill.quantization_gate import (
    _checkpoint_config,
    pro_quantization_installed,
    require_pro_for_checkpoint,
)
from openral_sim._quantization import (
    QuantPlan,
    checkpoint_to_load,
    finish_check,
    resolve_quant_plan,
    resolve_weights_files,
)
from openral_sim.registry import POLICIES
from safetensors.numpy import load, save

from tests.unit.fakes.fake_hub import FakeHub, fake_hub, use_hub

pytestmark = pytest.mark.skipif(
    pro_quantization_installed(), reason="OpenRAL Pro is installed: 8-bit weights are allowed"
)

_REPO = "lerobot/smolvla_libero"
_CHECKED, _MOVED, _DEFAULT = "a" * 40, "b" * 40, "c" * 40
_FP16 = save({"q.weight": np.ones((8, 8), np.float16)})
_INT8 = save({"q.weight": np.ones((8, 8), np.int8)})
_CONFIG = b'{"type": "no such policy", "hidden_size": "no such size", "text_config": 1}'
_PROCESSORS = {
    f"{name}processor_uri": f"hf://{_REPO}@{_CHECKED}/policy_{name}processor.json"
    for name in ("pre", "post")
}
_DEFAULT_PROCESSORS = {k: uri.replace(_CHECKED, _DEFAULT) for k, uri in _PROCESSORS.items()}


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHub]:
    files = {"model.safetensors": _FP16, "config.json": _CONFIG}
    with fake_hub(_REPO, _CHECKED, files) as served:
        served.commits[_MOVED] = {**files, "model.safetensors": _INT8}
        served.commits[_DEFAULT] = files
        served.moves_to = _MOVED
        use_hub(served.url, tmp_path / "hub", monkeypatch)
        yield served


def _skill(folder: Path, name: str, **changes: Any) -> str:
    """A copy of an in-tree rSkill with other weights, as the reference to load it by."""
    manifest = yaml.safe_load(Path(f"rskills/{name}/rskill.yaml").read_text())
    folder.mkdir(exist_ok=True)
    (folder / "rskill.yaml").write_text(yaml.safe_dump({**manifest, **changes}))
    return str(folder)


@pytest.mark.parametrize("source", [_REPO, f"hf://{_REPO}", f"hf://{_REPO}@main"])
def test_the_check_answers_with_the_commit_it_read(hub: FakeHub, source: str) -> None:
    checked = require_pro_for_checkpoint(source, what="a branch")
    assert checked == (f"{source.partition('@')[0]}@{_CHECKED}", True)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(source, what="after the branch moved")


def test_an_offline_start_loads_the_commit_the_first_start_noted(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = require_pro_for_checkpoint(_REPO, what="first start")
    repo, _, commit = first.source.partition("@")
    resolve_weights_files(repo, revision=commit)
    hub.main = _MOVED
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    assert require_pro_for_checkpoint(_REPO, what="second start").source == first.source


def test_nothing_reachable_and_nothing_cached_is_not_a_finished_check(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    for source in (_REPO, f"{_REPO}@{_CHECKED}"):
        assert require_pro_for_checkpoint(source, what="offline") == (source, False)


def test_the_streaming_loader_opens_the_checked_commit(hub: FakeHub, tmp_path: Path) -> None:
    """π0.5 streams the shards itself; it resolved the branch again and got int8 weights."""
    skill = _skill(tmp_path / "skill", "pi05-libero-int8", weights_uri=f"hf://{_REPO}")
    spec = VLASpec(id="pi05", weights_uri=skill, extra={"dtype": "bf16"})
    plan = resolve_quant_plan(spec, load_rskill_manifest(skill))
    repo, revision = checkpoint_to_load(plan, skill, adapter_name="π0.5")
    (path,) = resolve_weights_files(repo, revision=revision)
    assert Path(path).read_bytes() == _FP16


_POLICIES = {
    "act": "act-libero",
    "diffusion": "diffusion-pusht",
    "smolvla": "smolvla-libero",
    "xvla": "xvla-libero",
    "pi05": "pi05-libero-int8",
    "cosmos3": "cosmos3-edge-libero-bf16",
    "lingbot_vla_v2": "lingbot-vla-v2-robotwin-bf16",
    "gr00t": "gr00t-n17-libero",
}


def _env(family: str, skill: str) -> Any:
    scene = SimpleNamespace(cameras=None, observation_height=64, observation_width=64)
    return SimpleNamespace(
        vla=VLASpec(id=family, weights_uri=skill, device="cpu"),
        scene=scene,
        task=None,
        robot_description=None,
    )


def _load(family: str, skill: str) -> str:
    """Build the policy up to the config that names no policy; the error it stops with."""
    with pytest.raises(Exception) as caught:  # each library's own error
        POLICIES.get(family)(_env(family, skill))
    if isinstance(caught.value, ImportError) or "install with" in str(caught.value):
        pytest.skip(f"{family}: {caught.value}")
    return str(caught.value)


@pytest.mark.parametrize("family", _POLICIES)
def test_a_policy_loads_the_commit_that_was_checked(
    hub: FakeHub, tmp_path: Path, family: str
) -> None:
    unpinned = {k: uri.replace(f"@{_CHECKED}", "") for k, uri in _PROCESSORS.items()}
    changes = {"weights_uri": f"hf://{_REPO}", "processors": unpinned}
    _load(family, _skill(tmp_path / "skill", _POLICIES[family], **changes))
    assert hub.main == _MOVED  # the check has read the file list
    assert {commit for repo, commit in hub.served if repo == _REPO} == {_CHECKED}


def _with_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, **changes: Any
) -> str:
    """A skill whose selected variant is the checkpoint at ``_CHECKED``, not the default."""
    quantization = load_rskill_manifest(f"rskills/{name}").quantization
    assert quantization is not None
    dtype = quantization.dtype.value
    own = {dtype: {"weights_uri": f"hf://{_REPO}@{_CHECKED}"}}
    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", dtype)
    settings = {
        "weights_uri": f"hf://{_REPO}@{_DEFAULT}",
        "processors": _PROCESSORS,
        "quantization": {"dtype": "fp16", "variants": own},
    }
    folder = tmp_path / f"skill{len(list(tmp_path.glob('skill*')))}"  # manifests are cached by path
    return _skill(folder, name, **{**settings, **changes})


@pytest.mark.parametrize("family", _POLICIES)
def test_a_policy_loads_the_variant_that_was_checked(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    """The check read the variant's own checkpoint; the load took the skill's default one."""
    _load(family, _with_variant(tmp_path, monkeypatch, _POLICIES[family]))
    assert (_CHECKED, "config.json") in hub.opened
    # Of the default only the descriptions are read, to compare them with the variant's.
    of_default = {name for commit, name in hub.opened if commit == _DEFAULT}
    assert of_default
    assert all(name.endswith("config.json") for name in of_default)


@pytest.mark.parametrize("family", _POLICIES)
def test_a_variant_is_not_run_with_the_processors_of_the_default(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    """ACT gave an action of 1.0 for 100, without an error: the default's normalisation."""
    skill = _with_variant(tmp_path, monkeypatch, _POLICIES[family], processors=_DEFAULT_PROCESSORS)
    message = _load(family, skill)
    assert f"{_REPO}@{_CHECKED}, but processors" in message
    assert _DEFAULT_PROCESSORS["preprocessor_uri"] in message


def _describe(hub: FakeHub, commit: str, **config: object) -> None:
    files = dict(hub.commits[commit])
    files["config.json"] = json.dumps({"chunk_size": 50, "dtype": "float16", **config}).encode()
    hub.commits[commit] = files


@pytest.mark.parametrize(
    ("config", "names"),
    [
        ({"dtype": "bfloat16", "transformers_version": "5.6"}, ""),
        ({"chunk_size": 100}, "chunk_size"),
        ({"output_features": {"action": {"shape": [7]}}}, "output_features"),
        ({"resize_imgs_with_padding": [224, 224]}, "resize_imgs_with_padding"),
        ({"normalization_mapping": {"ACTION": "MIN_MAX"}}, "normalization_mapping"),
        ({"text_config": {"max_position_embeddings": 48}}, "text_config"),
    ],
)
def test_a_variant_has_to_describe_the_same_policy_as_the_default(
    hub: FakeHub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, object],
    names: str,
) -> None:
    """The manifest's contracts, chunk length and image size describe the default."""
    skill = _with_variant(tmp_path, monkeypatch, "act-libero")
    _describe(hub, _DEFAULT)
    _describe(hub, _CHECKED, **config)
    spec, manifest = VLASpec(id="act", weights_uri=skill), load_rskill_manifest(skill)
    if not names:
        assert resolve_quant_plan(spec, manifest).weights == f"hf://{_REPO}@{_CHECKED}"
        # A robot starts offline: what the first start read is enough.
        monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
        assert resolve_quant_plan(spec, manifest).variant_weights_uri is not None
        return
    with pytest.raises(ROSConfigError, match=f"differ in config.json: {names}"):
        resolve_quant_plan(spec, manifest)


def test_a_variant_that_cannot_be_compared_with_the_default_is_refused(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill = _with_variant(tmp_path, monkeypatch, "act-libero")
    hub.commits[_DEFAULT] = {"model.safetensors": _FP16}
    with pytest.raises(ROSConfigError, match="cannot be compared"):
        resolve_quant_plan(VLASpec(id="act", weights_uri=skill), load_rskill_manifest(skill))


@pytest.mark.parametrize("variant", [False, True], ids=["branch", "variant"])
def test_nat_vla_builds_from_what_was_checked(
    hub: FakeHub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    events_of: Any,
    variant: bool,
) -> None:
    """Its load stops at the tokenizer, before the weights, so the event before that counts."""
    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", "bf16")
    events = events_of("openral_sim.policies.nat_vla._log")
    changes: dict[str, Any] = {"weights_uri": f"hf://{_REPO}"}
    name = "nat-vla-so101-pretrained-bf16"
    if variant:
        extras = load_rskill_manifest(f"rskills/{name}").policy_extras
        # As shipped, its statistics are those of the default weights.
        skill = _with_variant(tmp_path, monkeypatch, name, processors=None)
        assert f"policy_extras.norm_stats is {extras['norm_stats']}" in _load("nat_vla", skill)
        without = {k: v for k, v in extras.items() if k not in {"norm_stats", "norm_tag"}}
        data = {"policy_extras": without, "dataset_uri": "hf://lerobot/svla_so101_pickplace"}
        skill = _with_variant(tmp_path, monkeypatch, name, processors=None, **data)
        assert "dataset_uri is hf://lerobot/svla_so101_pickplace" in _load("nat_vla", skill)
        assert not events
        own = {**extras, "norm_stats": f"hf://{_REPO}@{_CHECKED}/norm_stats.json"}
        skill = _with_variant(tmp_path, monkeypatch, name, processors=None, policy_extras=own)
    else:
        skill = _skill(tmp_path / "skill", name, **changes)
    _load("nat_vla", skill)
    (load,) = [event for event in events if event["event"] == "nat_vla.load"]
    assert (load["repo"], load["revision"]) == (_REPO, _CHECKED)


def _recorder(folder: Path) -> tuple[Path, Path]:
    """An interpreter that only notes its arguments, and the file it notes them in."""
    python, noted = folder / "python", folder / "arguments"
    python.write_text(f'#!/bin/sh\necho "$@" > {shlex.quote(str(noted))}\nexit 1\n')
    python.chmod(0o755)
    return python, noted


_SIDECAR_POLICIES = {
    "rldx": ("rldx1-ft-libero-nf4", 2),
    "lingbot_vla": ("lingbot-vla-4b-robotwin", 3),
    "internvla_n1": ("rskill-internvla_n1-mobile_base-vln", 1),
    "xr1": ("xr1-robocasa", 3),
}


def _start_sidecar(
    family: str, source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, str]:
    """The arguments a policy's launcher got ("" when it was not started), and the error.

    The interpreter that runs the launcher only notes the arguments and exits. RLDX would
    first install its sidecar; with auto-spawn off its error shows the command.
    """
    skill, cameras = _SIDECAR_POLICIES[family]
    monkeypatch.setenv("OPENRAL_RLDX_AUTO_SPAWN", "0")
    monkeypatch.setenv("OPENRAL_ALLOW_REMOTE_CODE", "1")
    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", "bf16")
    python, noted = _recorder(tmp_path)
    noted.unlink(missing_ok=True)
    monkeypatch.setattr(sys, "executable", str(python))
    reference = _skill(tmp_path / source[-3:], skill, weights_uri=source)  # manifests are cached
    extra = dict(load_rskill_manifest(reference).policy_extras)
    slots = [f"camera{i + 1}" for i in range(cameras)]
    env = SimpleNamespace(
        vla=VLASpec(id=family, weights_uri=reference, extra={**extra, "camera_keys": slots}),
        scene=SimpleNamespace(id="scene", cameras=slots, backend_options={}),
        sensors=[],
        robot_description=None,
    )
    with pytest.raises(ROSConfigError) as caught:
        POLICIES.get(family)(env).reset()
    return noted.read_text() if noted.exists() else "", str(caught.value)


@pytest.mark.parametrize("family", ["rldx", "lingbot_vla", "internvla_n1"])
def test_a_sidecar_is_told_to_load_the_commit_that_was_checked(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    arguments, error = _start_sidecar(family, f"hf://{_REPO}", tmp_path, monkeypatch)
    assert _CHECKED in (arguments or error)


@pytest.mark.parametrize("family", _SIDECAR_POLICIES)
def test_no_sidecar_starts_on_weights_nobody_checked(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    """The Hub failed for the check and answered the sidecar, which loaded int8 weights."""
    source = f"hf://{_REPO}@{_MOVED}"
    offline = "huggingface_hub.constants.HF_HUB_OFFLINE"
    monkeypatch.setattr(offline, True)
    arguments, error = _start_sidecar(family, source, tmp_path, monkeypatch)
    assert (arguments, "could be checked for weights" in error) == ("", True), error
    # Once the files are in the cache they are what the sidecar opens, so they are checked.
    monkeypatch.setattr(offline, False)
    for commit in (_MOVED, _CHECKED):
        for name in hub.commits[commit]:
            hf_hub_download(_REPO, name, revision=commit)
    monkeypatch.setattr(offline, True)
    arguments, error = _start_sidecar(family, source, tmp_path, monkeypatch)
    assert (arguments, "q.weight" in error) == ("", True), error
    arguments, error = _start_sidecar(family, f"hf://{_REPO}@{_CHECKED}", tmp_path, monkeypatch)
    assert _CHECKED in arguments or "rldx sidecar at" in error, error  # past the check


def test_no_behavior_sidecar_starts_on_a_folder_that_lacks_a_weight_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its copy may still be running; the sidecar would load a shard nobody had checked."""
    (tmp_path / "config.json").write_bytes(_CONFIG)
    (tmp_path / "part-1.safetensors").write_bytes(_FP16)
    (tmp_path / "model.safetensors.index.json").write_text(_INDEX)
    monkeypatch.setenv("OPENRAL_BEHAVIOR_GROOT_CHECKPOINT", str(tmp_path))
    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", "bf16")
    env = _env("gr00t_b1k", "rskills/gr00t-n17-b1k-turning-on-radio")
    with pytest.raises(ROSConfigError, match="A file is missing on disk"):
        POLICIES.get("gr00t_b1k")(env)


_BACKENDS = {
    "sam3-locator": "detector",
    "omdet-turbo-locator": "detector",
    "rskill-sam2_1-any-grasped_object_mask": "segmenter",
    "sam3-grasped-object-mask": "segmenter",
    "qwen35-4b-nf4": "vlm",
    "robometer-4b": "reward",
    "topreward-qwen3vl-4b-nf4": "reward",
}


def _backend(hub: FakeHub, skill: str, source: str) -> Any:
    """The skill's model backend with other weights, nothing loaded yet."""
    from openral_runner.backends.gstreamer.detector_factory import build_manifest_detector
    from openral_runner.backends.gstreamer.qwen_scene_vlm import build_scene_vlm
    from openral_runner.backends.gstreamer.segmenter_factory import build_manifest_segmenter
    from openral_runner.backends.reward.robometer_reward import build_reward_monitor

    if skill == "topreward-qwen3vl-4b-nf4":
        processor = {"tokenizer.json": b"{}", "video_preprocessor_config.json": b"{}"}
        hub.commits = {commit: {**files, **processor} for commit, files in hub.commits.items()}
    manifest = load_rskill_manifest(f"rskills/{skill}")
    manifest = manifest.model_copy(update={"weights_uri": source})
    build: Any = {
        "detector": lambda: build_manifest_detector(manifest)[0],
        "segmenter": lambda: build_manifest_segmenter(manifest),
        "vlm": lambda: build_scene_vlm(manifest),
        "reward": lambda: build_reward_monitor(manifest),
    }[_BACKENDS[skill]]
    backend = build()
    backend._auto_spawn = False  # the VLM: no sidecar process
    return backend


def _load_error(backend: Any) -> Exception:
    """What the backend's load stops with: the checkpoints hold no loadable model."""
    with pytest.raises(Exception) as caught:  # each library's own error
        backend._ensure_ready()
    if isinstance(caught.value, ImportError) or isinstance(caught.value.__cause__, ImportError):
        pytest.skip(str(caught.value))
    return caught.value


@pytest.mark.parametrize("skill", _BACKENDS)
def test_a_perception_model_loads_the_commit_that_was_checked(hub: FakeHub, skill: str) -> None:
    backend = _backend(hub, skill, f"hf://{_REPO}")
    error = _load_error(backend)
    assert {commit for repo, commit in hub.served if repo == _REPO} == {_CHECKED}
    if _BACKENDS[skill] == "vlm":
        assert backend._weights_source == f"{_REPO}@{_CHECKED}"
        return
    # The check alone asks for that commit too, so the error has to come out of the loader.
    # Robometer has its weights by the time it asks for the processor of another repo.
    assert _loader(skill) in _called(error)


def _loader(skill: str) -> str:
    return "local_snapshot_dir" if skill == "robometer-4b" else "from_pretrained"


def _called(error: Exception) -> set[str]:
    return {frame.name for frame in traceback.extract_tb(error.__traceback__)}


_IN_PROCESS = [skill for skill, kind in _BACKENDS.items() if kind != "vlm"]


@pytest.mark.parametrize("skill", _IN_PROCESS)
def test_a_perception_model_does_not_load_weights_nobody_checked(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch, skill: str
) -> None:
    """The Hub failed for the check and answered the load, which took int8 weights."""
    offline = "huggingface_hub.constants.HF_HUB_OFFLINE"
    backend = _backend(hub, skill, f"hf://{_REPO}@{_MOVED}")
    monkeypatch.setattr(offline, True)
    for _ in range(2):  # a refused load is not remembered as a checked one
        error = _load_error(backend)
        assert isinstance(error, ROSConfigError)
        assert "could be checked for weights" in str(error)
        assert _loader(skill) not in _called(error)
    monkeypatch.setattr(offline, False)
    assert "q.weight" in str(_load_error(backend))


@pytest.mark.parametrize("skill", _IN_PROCESS)
def test_a_perception_model_still_loads_from_the_cache_without_a_network(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch, skill: str
) -> None:
    """Also from a cache with no list of the repo's files, as an older start left it."""
    backend = _backend(hub, skill, f"hf://{_REPO}@{_CHECKED}")
    for name in hub.commits[_CHECKED]:
        hf_hub_download(_REPO, name, revision=_CHECKED)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    error = _load_error(backend)
    assert _loader(skill) in _called(error), error


def test_the_depth_launcher_passes_the_commit_that_was_checked(
    hub: FakeHub, tmp_path: Path
) -> None:
    _, noted = _launch_depth(hub, tmp_path, f"hf://{_REPO}", offline=False)
    assert _CHECKED in noted


def test_the_depth_launcher_does_not_start_a_sidecar_on_weights_nobody_checked(
    hub: FakeHub, tmp_path: Path
) -> None:
    """The sidecar may reach the Hub after the check did not."""
    source = f"hf://{_REPO}@{_CHECKED}"
    error, noted = _launch_depth(hub, tmp_path, source, offline=True)
    assert ("could be checked for weights" in error, noted) == (True, ""), error
    for name in hub.commits[_CHECKED]:
        hf_hub_download(_REPO, name, revision=_CHECKED)
    error, noted = _launch_depth(hub, tmp_path, source, offline=True)
    assert _CHECKED in noted, error


def test_a_depth_engine_plan_goes_to_its_backend_without_a_network(
    hub: FakeHub, tmp_path: Path
) -> None:
    """Its repo has no config and no header, so no cache could ever finish that check."""
    source = f"hf://{_REPO}@{_CHECKED}"
    error, noted = _launch_depth(hub, tmp_path, source, offline=True, runtime="tensorrt")
    assert "runtime 'tensorrt' has no backend" in error and noted == ""


def _launch_depth(
    hub: FakeHub, tmp_path: Path, source: str, *, offline: bool, **changes: object
) -> tuple[str, str]:
    """Its error, and the arguments the sidecar got ("": it was not started).

    In a process of its own, since the launcher replaces itself with the sidecar.
    """
    python, noted = _recorder(tmp_path)
    skill = _skill(tmp_path / "skill", "rskill-da3_small-any-depth", weights_uri=source, **changes)
    argv = ["depth", "--manifest", f"{skill}/rskill.yaml", "--port", "1"]
    code = (
        f"import runpy, sys; sys.argv, sys.executable = {argv!r}, {str(python)!r}; "
        "runpy.run_path('tools/depth_estimator_sidecar.py', run_name='__main__')"
    )
    env = {**os.environ, "HF_ENDPOINT": hub.url, "HF_HUB_CACHE": str(tmp_path / "hub")}
    env["HF_HUB_OFFLINE"] = "1" if offline else "0"
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, check=False, capture_output=True, text=True
    )
    return done.stderr, noted.read_text() if noted.exists() else ""


def _cache_without_a_file_list() -> str:
    """``main`` in the cache, file by file: the client then has no list of its files."""
    for name in ("config.json", "model.safetensors"):
        file = hf_hub_download(_REPO, name)
    return str(Path(file).parent)


@pytest.mark.parametrize("answer", ["unreachable", 401, 503])
def test_a_cached_skill_loads_when_the_hub_does_not_answer(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str | int
) -> None:
    """An unpinned skill loads a commit, for which the Hub client does not try its cache."""
    hub.moves_to = ""
    folder = local_snapshot_dir(_REPO)
    if isinstance(answer, int):
        hub.listing_status = answer
    else:
        use_hub("http://127.0.0.1:9", tmp_path / "hub", monkeypatch)
    assert local_snapshot_dir(_REPO, revision=_CHECKED) == folder
    with pytest.raises((httpx.HTTPError, OSError)) as caught:
        local_snapshot_dir(_REPO, revision=_MOVED)
    assert not isinstance(caught.value, LocalEntryNotFoundError)  # the Hub's own error


def test_an_unpinned_skill_without_a_file_list_needs_the_hub_or_offline_mode(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stricter than before the check named the commit: the client then read the branch."""
    _cache_without_a_file_list()
    changes = {"weights_uri": f"hf://{_REPO}", "processors": _PROCESSORS}
    skill = _skill(tmp_path / "skill", "act-libero", **changes)
    hub.listing_status = 503
    assert "503" in _load("act", skill)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    assert "503" not in _load("act", skill)  # lerobot's own error: this config names no policy


@pytest.mark.parametrize("branch", [None, "main"])
def test_a_branch_from_the_cache_needs_the_file_list_too(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch, branch: str | None
) -> None:
    """The client returns the cached folder of a branch without an error when the Hub is down."""
    hub.moves_to = ""
    hf_hub_download(_REPO, "config.json", revision=branch)
    hub.listing_status = 503
    with pytest.raises(httpx.HTTPError, match="503"):
        local_snapshot_dir(_REPO, revision=branch)
    with monkeypatch.context() as offline:
        offline.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
        part = local_snapshot_dir(_REPO, revision=branch)
    hub.listing_status = 200
    assert local_snapshot_dir(_REPO, revision=branch) == part
    assert (Path(part) / "model.safetensors").exists()
    hub.listing_status = 503
    assert local_snapshot_dir(_REPO, revision=branch) == part


@pytest.mark.parametrize("branch", [None, "main"])
def test_a_branch_loads_from_a_cache_that_takes_no_file_list(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch, branch: str | None
) -> None:
    """The client only warns when it cannot write the list, as in a read-only image."""
    hub.moves_to = ""
    folder = _cache_without_a_file_list()
    trees = Path(folder).parents[1] / "trees"
    trees.write_text("a file where the client wants its folder")
    assert local_snapshot_dir(_REPO, revision=branch) == folder
    hub.listing_status = 503
    with pytest.raises(httpx.HTTPError, match="503"):
        local_snapshot_dir(_REPO, revision=branch)


def _plan(source: str, **settings: Any) -> QuantPlan:
    manifest = load_rskill_manifest("rskills/act-libero").model_copy(update={"weights_uri": source})
    return resolve_quant_plan(VLASpec(id="act", weights_uri=""), manifest, **settings)


def test_what_the_check_could_not_read_is_checked_before_the_load(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Hub answered the download after it had not answered the check: int8 weights ran."""
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    plan = _plan(f"hf://{_REPO}@{_MOVED}")
    with pytest.raises(ROSConfigError, match="could not be checked"):
        checkpoint_to_load(plan, "rskills/act-libero", adapter_name="ACT")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        checkpoint_to_load(plan, "rskills/act-libero", adapter_name="ACT")


@pytest.mark.parametrize("branch", ["main", None])
def test_a_branch_that_moves_after_an_unfinished_check_is_not_followed(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch, branch: str | None
) -> None:
    """The checked branch stayed a branch, so the load took the commit it named by then."""
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    plan = _plan(f"hf://{_REPO}" + (f"@{branch}" if branch else ""))
    assert not plan.finished
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    repo, revision = finish_check(plan, _REPO, branch, what="ACT")
    assert hub.main == _MOVED
    (weights,) = resolve_weights_files(repo, revision=revision)
    assert (revision, Path(weights).read_bytes()) == (_CHECKED, _FP16)


def test_an_offline_start_from_an_old_cache_loads_what_it_checked(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _cache_without_a_file_list()
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    plan = _plan(f"hf://{_REPO}@{_CHECKED}")
    assert not plan.finished
    loaded = checkpoint_to_load(plan, "rskills/act-libero", adapter_name="ACT")
    assert loaded == (_REPO, _CHECKED)
    assert local_snapshot_dir(_REPO, revision=_CHECKED) == folder
    # The base of a LoRA is compared with the repo its adapter names, so it stays a repo.
    assert finish_check(plan, _REPO, None, what="LoRA base") == (_REPO, _CHECKED)


def test_pi05_starts_beside_an_unreadable_file_it_does_not_open(
    hub: FakeHub, tmp_path: Path
) -> None:
    """Its streamer opens ``model.safetensors`` only, not an adapter left next to it."""
    hub.moves_to = ""
    pointer = b"version https://git-lfs.github.com/spec/v1"
    hub.commits[_CHECKED] = {**hub.commits[_CHECKED], "adapter_model.safetensors": pointer}
    with pytest.raises(ROSConfigError, match="safetensors header"):
        _plan(f"hf://{_REPO}@{_CHECKED}")
    changes = {"weights_uri": f"hf://{_REPO}@{_CHECKED}", "processors": _PROCESSORS}
    skill = _skill(tmp_path / "skill", "pi05-libero-int8", **changes)
    assert "safetensors header" not in _load("pi05", skill)


def test_a_folder_without_one_of_its_shards_is_not_a_finished_check(tmp_path: Path) -> None:
    """A shard that arrives later was loaded without a check."""
    index = {"weight_map": {"q.weight": "part-1.safetensors", "r.weight": "part-2.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "part-1.safetensors").write_bytes(_FP16)
    assert not require_pro_for_checkpoint(str(tmp_path), what="half a download").finished
    with pytest.raises(ROSConfigError, match="lacks a weight file"):
        finish_check(_plan(f"local://{tmp_path}"), str(tmp_path), None, what="ACT")
    (tmp_path / "part-2.safetensors").write_bytes(_FP16)
    assert require_pro_for_checkpoint(str(tmp_path), what="all of it").finished
    missing = f"local://{tmp_path / 'later'}"
    assert not require_pro_for_checkpoint(missing, what="not there yet").finished


def test_a_start_after_an_unfinished_check_takes_the_same_processors(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """π0.5 got a folder, took it for a converted checkpoint and used the processors in it."""
    from openral_sim.policies.pi05 import _resolve_pretrained_path

    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    for commit, name in ((_CHECKED, "of the weights"), (_DEFAULT, "of the manifest")):
        pipeline = json.dumps({"name": name, "steps": []}).encode()
        both = {f"policy_{kind}processor.json": pipeline for kind in ("pre", "post")}
        hub.commits[commit] = {**hub.commits[commit], **both}
    changes = {"weights_uri": f"hf://{_REPO}@{_CHECKED}", "processors": _DEFAULT_PROCESSORS}
    skill = _skill(tmp_path / "skill", "pi05-libero-int8", **changes)
    spec, manifest = VLASpec(id="pi05", weights_uri=skill), load_rskill_manifest(skill)
    plan = resolve_quant_plan(spec, manifest, loader="lerobot")
    used = []
    for start in (plan, plan._replace(finished=False)):
        repo, revision = checkpoint_to_load(start, skill, adapter_name="π0.5")
        folder = Path(_resolve_pretrained_path(spec, repo, revision))
        used.append(json.loads((folder / "policy_preprocessor.json").read_text())["name"])
    assert used == ["of the manifest"] * 2


def test_a_part_of_a_snapshot_does_not_stand_in_for_the_checkpoint(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading one file leaves a folder; without a file list the client returned that folder."""
    hf_hub_download(_REPO, "config.json")
    processors = ["*.safetensors", "*.md"]  # what the bf16 Robometer leaves out
    hub.listing_status = 503
    for patterns in ([], processors):
        with pytest.raises(httpx.HTTPError):
            local_snapshot_dir(_REPO, revision=_CHECKED, ignore_patterns=patterns)
    hub.listing_status = 200
    folder = local_snapshot_dir(_REPO, revision=_CHECKED, ignore_patterns=processors)
    hub.listing_status = 503
    again = local_snapshot_dir(_REPO, revision=_CHECKED, ignore_patterns=processors)
    assert again == folder
    use_hub("http://127.0.0.1:9", tmp_path / "hub", monkeypatch)
    with pytest.raises((httpx.HTTPError, OSError)):  # the list names the weights, too
        local_snapshot_dir(_REPO, revision=_CHECKED)


@pytest.mark.parametrize("patterns", [["*.safetensors", "*.md"], []], ids=["processor", "all"])
def test_the_cached_file_list_shows_that_a_processor_file_is_missing(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patterns: list[str]
) -> None:
    """The first patterns are those of the bf16 Robometer, which takes only the processor."""
    hub.commits[_CHECKED] = {**hub.commits[_CHECKED], "tokenizer.json": b"{}"}
    folder = local_snapshot_dir(_REPO, revision=_CHECKED, ignore_patterns=patterns)
    use_hub("http://127.0.0.1:9", tmp_path / "hub", monkeypatch)
    assert local_snapshot_dir(_REPO, revision=_CHECKED, ignore_patterns=patterns) == folder
    (Path(folder) / "tokenizer.json").unlink()
    with pytest.raises((httpx.HTTPError, OSError)):
        local_snapshot_dir(_REPO, revision=_CHECKED, ignore_patterns=patterns)


def _gr00t_files() -> dict[str, bytes]:
    """A raw GR00T N1.7 checkpoint, with a model of no size."""
    robot = "libero_sim"
    modalities = {
        "state": {"modality_keys": ["x"], "delta_indices": [0]},
        "action": {"modality_keys": ["x"], "delta_indices": [0]},
    }
    limits = {"x": {"min": [-1.0], "max": [1.0]}}
    layout: dict[str, Any] = {
        # No model of this size can be built, so the load ends there.
        "config.json": {"model_type": "Gr00tN1d7", "action_horizon": 1, "hidden_size": "none"},
        "processor_config.json": {"processor_kwargs": {"modality_configs": {robot: modalities}}},
        "statistics.json": {robot: {"state": limits, "action": limits}},
        "embodiment_id.json": {robot: 7},
    }
    small = {name: json.dumps(content).encode() for name, content in layout.items()}
    return {"model.safetensors": _FP16, **small}


@pytest.mark.parametrize("branch", [None, "main"])
def test_gr00t_does_not_start_from_a_part_of_a_pinned_snapshot(
    hub: FakeHub, tmp_path: Path, branch: str | None
) -> None:
    """Without ``embodiment_id.json`` lerobot takes the robot's id from a table of its own.

    That a cached branch names the same commit says nothing about the files.
    """
    hub.commits[_CHECKED] = _gr00t_files()
    skill = _skill(
        tmp_path / "skill",
        "gr00t-n17-libero",
        weights_uri=f"hf://{_REPO}@{_CHECKED}",
        processors=None,
    )
    for name in set(hub.commits[_CHECKED]) - {"embodiment_id.json"}:
        hf_hub_download(_REPO, name, revision=branch or _CHECKED)
    hub.listing_status = 503
    assert "503" in _load("gr00t", skill)
    hub.listing_status = 200
    local_snapshot_dir(_REPO, revision=_CHECKED)  # an earlier start: it leaves the file list
    hub.listing_status = 503
    assert "503" not in _load("gr00t", skill)  # lerobot's own error: this holds no model


@pytest.mark.parametrize("start", ["offline", "a folder"])
@pytest.mark.parametrize("ids", [None, {"another_robot": 3}])
def test_gr00t_refuses_a_checkpoint_that_does_not_name_its_action_head(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start: str, ids: Any
) -> None:
    """Offline the Hub client takes its cache as it is, and a folder is not checked at all."""
    files = _gr00t_files()
    del files["embodiment_id.json"]
    if ids is not None:
        files["embodiment_id.json"] = json.dumps(ids).encode()
    hub.commits[_CHECKED] = files
    hub.moves_to = ""
    folder = {Path(hf_hub_download(_REPO, name)).parent for name in files}.pop()
    source = f"local://{folder}" if start == "a folder" else f"hf://{_REPO}"
    skill = _skill(tmp_path / "skill", "gr00t-n17-libero", weights_uri=source, processors=None)
    if start == "offline":
        monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    hub.listing_status = 503
    assert "embodiment_id.json" in (message := _load("gr00t", skill)), message
    assert "action head" in message


def test_a_policy_that_opens_single_files_still_starts_from_them(hub: FakeHub) -> None:
    """π0.5 and SmolVLA never ask for a snapshot, so their cache holds no file list."""
    for name in ("config.json", "model.safetensors"):
        hf_hub_download(_REPO, name, revision=_CHECKED)
    hub.listing_status = 503
    plan = _plan(f"hf://{_REPO}@{_CHECKED}")
    assert not plan.finished
    loaded = checkpoint_to_load(plan, "rskills/act-libero", adapter_name="π0.5")
    assert loaded == (_REPO, _CHECKED)
    (weights,) = resolve_weights_files(_REPO, revision=_CHECKED)
    assert Path(weights).read_bytes() == _FP16
    with pytest.raises(httpx.HTTPError):  # a policy that opens the folder is refused
        local_snapshot_dir(_REPO, revision=_CHECKED)


_INDEX = json.dumps({"weight_map": {"q": "part-1.safetensors", "r": "part-2.safetensors"}})


@pytest.mark.parametrize("loader", ["lerobot", "transformers"])
@pytest.mark.parametrize(
    ("cached", "enough"),
    [
        (["adapter_model.safetensors"], False),
        (["old/model.safetensors"], False),
        (["model.safetensors.index.json", "part-1.safetensors"], False),
        (["model.safetensors.index.json", "part-1.safetensors", "part-2.safetensors"], True),
        (["model.safetensors", "adapter_model.safetensors"], True),
    ],
    ids=["only-a-lora", "a-folder-below", "one-shard", "every-shard", "the-model"],
)
def test_the_cache_has_to_hold_the_weights_the_load_opens(
    hub: FakeHub, cached: list[str], enough: bool, loader: Any
) -> None:
    """Any weight file passed, and π0.5 then fetched ``model.safetensors`` without a check."""
    files = {name: _INDEX.encode() if name.endswith(".json") else _FP16 for name in cached}
    hub.commits[_CHECKED] = {"config.json": _CONFIG, **files}
    source = f"hf://{_REPO}@{_CHECKED}"
    for name in hub.commits[_CHECKED]:
        hf_hub_download(_REPO, name, revision=_CHECKED)
    hub.listing_status = 503
    plan = QuantPlan("bf16", False, "manifest", {}, weights=source, finished=False, loader=loader)
    if enough:
        assert finish_check(plan, _REPO, _CHECKED, what="π0.5") == (_REPO, _CHECKED)
        assert quantization_gate.require_finished_check(source, what="a sidecar") == source
    else:
        with pytest.raises(ROSConfigError, match="could not be checked"):
            finish_check(plan, _REPO, _CHECKED, what="π0.5")
        with pytest.raises(ROSConfigError, match="be checked"):
            quantization_gate.require_finished_check(source, what="a sidecar")


def test_a_lora_skill_still_starts_from_its_cached_adapter(hub: FakeHub) -> None:
    hub.commits[_CHECKED] = {"adapter_config.json": b"{}", "adapter_model.safetensors": _FP16}
    for name in hub.commits[_CHECKED]:
        hf_hub_download(_REPO, name, revision=_CHECKED)
    hub.listing_status = 503
    source = f"hf://{_REPO}@{_CHECKED}"
    plan = QuantPlan("bf16", False, "manifest", {}, None, source, source, False, "lerobot")
    loaded = checkpoint_to_load(plan, "rskills/act-libero", adapter_name="π0.5")
    assert loaded == (_REPO, _CHECKED)


@pytest.mark.parametrize("revision", ["", "@main", f"@{_CHECKED}"])
def test_a_sidecar_gets_the_commit_whose_files_were_checked(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch, revision: str
) -> None:
    """The branch came back, so the sidecar and its ping named whatever it means by then."""
    offline = "huggingface_hub.constants.HF_HUB_OFFLINE"
    monkeypatch.setattr(offline, True)
    check = quantization_gate.require_pro_for_checkpoint

    def then_a_download_ends(source: str, **kwargs: Any) -> Any:
        checked = check(source, **kwargs)
        monkeypatch.setattr(offline, False)
        for name in ("config.json", "model.safetensors"):
            hf_hub_download(_REPO, name, revision=revision[1:] or None)
        monkeypatch.setattr(offline, True)
        return checked

    monkeypatch.setattr(quantization_gate, "require_pro_for_checkpoint", then_a_download_ends)
    loaded = quantization_gate.require_finished_check(f"hf://{_REPO}{revision}", what="a sidecar")
    assert loaded == f"hf://{_REPO}@{_CHECKED}"


def test_weights_that_arrive_during_the_check_are_checked_too(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another download ended in between: its files were there, and nobody had read them."""
    hub.commits[_CHECKED] = {"config.json": _CONFIG, "model.safetensors": _INT8}
    hf_hub_download(_REPO, "config.json", revision=_CHECKED)
    offline = "huggingface_hub.constants.HF_HUB_OFFLINE"
    monkeypatch.setattr(offline, True)
    check = quantization_gate.require_pro_for_checkpoint

    def then_the_download_ends(source: str, **kwargs: Any) -> Any:
        checked = check(source, **kwargs)
        monkeypatch.setattr(offline, False)
        hf_hub_download(_REPO, "model.safetensors", revision=_CHECKED)
        monkeypatch.setattr(offline, True)
        return checked

    monkeypatch.setattr(quantization_gate, "require_pro_for_checkpoint", then_the_download_ends)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        quantization_gate.require_finished_check(f"hf://{_REPO}@{_CHECKED}", what="a sidecar")


@pytest.mark.parametrize(
    "skill", ["locateanything-3b-nf4", "open-vision-banana-4b", "qwen35-4b-nf4"]
)
def test_no_sidecar_is_asked_before_its_weights_are_checked(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch, skill: str
) -> None:
    """After an unfinished check it was, and the sidecar may reach the Hub when we do not."""
    from openral_runner.backends.gstreamer.detector_factory import build_manifest_detector
    from openral_runner.backends.gstreamer.qwen_scene_vlm import build_scene_vlm

    names = [
        f"{part}/{file}"
        for part in ("ovb", "text_encoder", "vae")
        for file in hub.commits[_CHECKED]
    ]
    files = hub.commits[_CHECKED]
    hub.commits[_CHECKED] = {**files, **{name: files[name.split("/")[1]] for name in names}}
    manifest = load_rskill_manifest(f"rskills/{skill}")
    manifest = manifest.model_copy(update={"weights_uri": f"hf://{_REPO}@{_CHECKED}"})
    vlm = skill == "qwen35-4b-nf4"
    backend: Any = build_scene_vlm(manifest) if vlm else build_manifest_detector(manifest)[0]
    backend._auto_spawn, backend._port = False, 9  # no sidecar: a check that passes ends there
    if skill == "open-vision-banana-4b":
        backend._base_pipeline, backend._transformer_subfolder = f"{_REPO}@{_CHECKED}", "ovb"
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    for _ in range(2):
        with pytest.raises(ROSConfigError, match="could be checked for weights"):
            backend._ensure_ready()
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    for name in hub.commits[_CHECKED]:  # what a sidecar leaves: its files, and no file list
        hf_hub_download(_REPO, name, revision=_CHECKED)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with pytest.raises(ROSConfigError, match=r"no .* sidecar at"):
        backend._ensure_ready()


@pytest.mark.parametrize("load", ["check_weights", "_ensure_ready"])
def test_the_ovb_sidecar_gets_the_commits_that_were_checked(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load: str
) -> None:
    """It was told the branch, and the base's two folders could come from two commits."""
    pytest.importorskip("zmq")
    files = {f"{part}/model.safetensors": _FP16 for part in ("ovb", "text_encoder", "vae")}
    for commit in (_CHECKED, _MOVED):
        hub.commits[commit] = files
    backend = _sidecar_client("open-vision-banana-4b", monkeypatch)
    backend._weights_checked, backend._transformer_subfolder = False, "ovb"
    backend._weights_source = backend._base_pipeline = f"{_REPO}@main"
    backend._auto_spawn, backend._port = False, 9
    backend._request_timeout_ms = 500
    if load == "check_weights":
        backend.check_weights()
        assert backend._weights_checked
    else:
        with pytest.raises(ROSConfigError, match=r"no .* sidecar at"):
            backend._ensure_ready()
    assert backend._weights_source == f"{_REPO}@{_CHECKED}"
    assert backend._base_pipeline == f"{_REPO}@{_MOVED}"  # it moved after the first check
    assert (_REPO, _DEFAULT) not in hub.served


_SIDECARS = {
    "locateanything-3b-nf4": "OPENRAL_LOCATEANYTHING_SIDECAR",
    "open-vision-banana-4b": "OPENRAL_OVB_SIDECAR",
    "qwen35-4b-nf4": "OPENRAL_QWEN_VLM_SIDECAR",
}


def _sidecar_client(skill: str, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The client of an in-tree sidecar skill, for the test Hub's checkpoint."""
    from openral_runner.backends.gstreamer.detector_factory import build_manifest_detector
    from openral_runner.backends.gstreamer.qwen_scene_vlm import build_scene_vlm

    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", "bf16")
    manifest = load_rskill_manifest(f"rskills/{skill}")
    manifest = manifest.model_copy(update={"weights_uri": f"hf://{_REPO}@{_CHECKED}"})
    vlm = skill == "qwen35-4b-nf4"
    backend: Any = build_scene_vlm(manifest) if vlm else build_manifest_detector(manifest)[0]
    backend._weights_checked = True  # the check itself has its own tests
    return backend


@contextmanager
def _sidecar(answers: list[tuple[float, bytes]]) -> Iterator[tuple[int, list[str]]]:
    """A server that answers the next request with the next (delay, reply); the asked ops."""
    msgpack = pytest.importorskip("msgpack")
    zmq = pytest.importorskip("zmq")
    socket = zmq.Context.instance().socket(zmq.REP)
    port = socket.bind_to_random_port("tcp://127.0.0.1")
    asked: list[str] = []

    def serve() -> None:
        for delay, reply in answers:
            if not socket.poll(5_000):
                return
            asked.append(msgpack.unpackb(socket.recv(), raw=False)["op"])
            time.sleep(delay)
            socket.send(reply)

    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    try:
        yield port, asked
    finally:
        worker.join(timeout=10)
        socket.close(linger=0)


def _identities(backend: Any) -> tuple[bytes, bytes, bytes]:
    """A reply of the sidecar ``backend`` asks for, of another, and of one that is older."""
    msgpack = pytest.importorskip("msgpack")
    names = {
        "model": f"{_REPO}@{_CHECKED}",
        "quantization": getattr(backend, "_quantization", ""),
        "subfolder": getattr(backend, "_transformer_subfolder", ""),
        "base": getattr(backend, "_base_pipeline", ""),
        "instance": "1",
    }
    replies = (
        {"ok": True, "identity": names},
        {"ok": True, "identity": {**names, "model": "another"}},
        {"ok": True, **names},
    )
    ours, another, older = (msgpack.packb(reply, use_bin_type=True) for reply in replies)
    return ours, another, older


@pytest.mark.parametrize("skill", _SIDECARS)
def test_after_a_timeout_the_sidecar_is_checked_again(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch, skill: str
) -> None:
    """Another sidecar took the port while a request waited, and got the next request."""
    zmq = pytest.importorskip("zmq")
    backend = _sidecar_client(skill, monkeypatch)
    backend._auto_spawn, backend._request_timeout_ms = False, 500
    ours, another, _ = _identities(backend)
    answers = [(0.0, ours), (1.0, ours), *[(0.0, ours)] * 3, (1.0, ours), (0.0, another)]
    with _sidecar(answers) as (backend._port, asked):
        try:
            backend._ensure_ready()
            with pytest.raises(zmq.error.Again):
                backend._rpc({"op": "slow"})
            time.sleep(0.8)
            for _ in range(2):  # the same sidecar: it goes on, after one ping
                assert backend._rpc({"op": "frame"}) == {"ok": True}
            with pytest.raises(zmq.error.Again):
                backend._rpc({"op": "slow"})
            time.sleep(0.8)
            with pytest.raises(ROSConfigError, match=r"serves .*another"):
                backend._rpc({"op": "frame"})
        finally:
            backend.close()
    assert asked == ["ping", "slow", "ping", "frame", "frame", "slow", "ping"]


@pytest.mark.parametrize("later", ["another", "older"])
@pytest.mark.parametrize("skill", _SIDECARS)
def test_an_answer_of_a_sidecar_that_came_between_two_frames_is_not_used(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch, skill: str, later: str
) -> None:
    """The socket connects to the new one by itself, and no request had failed."""
    backend = _sidecar_client(skill, monkeypatch)
    backend._auto_spawn = False
    ours, another, older = _identities(backend)
    stranger = another if later == "another" else older
    with _sidecar([(0.0, ours), (0.0, ours), (0.0, stranger), (0.0, stranger)]) as (port, asked):
        backend._port = port
        try:
            backend._ensure_ready()
            assert backend._rpc({"op": "frame"}) == {"ok": True}
            with pytest.raises(ROSConfigError, match=r"another'|does not say what it loaded"):
                backend._rpc({"op": "frame"})
            with pytest.raises(ROSConfigError, match=r"another'|does not say what it loaded"):
                backend._ensure_ready()  # what the next frame does: no frame for the stranger
        finally:
            backend.close()
    assert asked == ["ping", "frame", "frame", "ping"]


@pytest.mark.parametrize("skill", _SIDECARS)
def test_a_first_ping_that_cannot_be_read_does_not_open_the_way(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch, skill: str
) -> None:
    """The socket was kept, and the next frame went out on it without a check."""
    backend = _sidecar_client(skill, monkeypatch)
    backend._auto_spawn = False
    _, another, _ = _identities(backend)
    with _sidecar([(0.0, b"\xc1"), (0.0, another)]) as (backend._port, asked):
        try:
            with pytest.raises(Exception):  # noqa: B017  # reason: msgpack's own error types
                backend._ensure_ready()
            with pytest.raises(ROSConfigError, match=r"serves .*another"):
                backend._ensure_ready()
        finally:
            backend.close()
    assert asked == ["ping", "ping"]


@pytest.mark.parametrize("ends", [True, False], ids=["exits", "never answers"])
@pytest.mark.parametrize("skill", _SIDECARS)
def test_after_a_failed_boot_the_next_sidecar_is_checked_too(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skill: str, ends: bool
) -> None:
    """The socket stayed, so the next call used whatever answered on the port by then."""
    msgpack = pytest.importorskip("msgpack")
    zmq = pytest.importorskip("zmq")
    backend = _sidecar_client(skill, monkeypatch)
    pid = tmp_path / "pid"
    script = tmp_path / "sidecar.py"
    note = f"import os, time; open({str(pid)!r}, 'w').write(str(os.getpid()))"
    script.write_text(note if ends else f"{note}; time.sleep(60)")
    monkeypatch.setenv(_SIDECARS[skill], str(script))
    reply = zmq.Context.instance().socket(zmq.REP)
    port = backend._port = reply.bind_to_random_port("tcp://127.0.0.1")
    reply.unbind(f"tcp://127.0.0.1:{port}")
    backend._boot_timeout_s = 20.0 if ends else 2.0
    with pytest.raises(ROSConfigError, match="exited early" if ends else "not ready"):
        backend._ensure_ready()
    assert not Path(f"/proc/{pid.read_text()}").exists()

    def serve() -> None:
        if reply.poll(20_000):
            reply.recv()
            answer = {"ok": True, "identity": {"model": "another", "instance": "1"}}
            reply.send(msgpack.packb(answer, use_bin_type=True))

    reply.bind(f"tcp://127.0.0.1:{port}")
    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    try:
        with pytest.raises(ROSConfigError, match=r"serves .*another"):
            backend._ensure_ready()
    finally:
        backend.close()
        worker.join(timeout=5)
        reply.close(linger=0)


@pytest.mark.parametrize("skill", ["openvla-oft-simpler-widowx-nf4", "molmoact2-libero-nf4"])
def test_a_transformers_policy_finishes_the_check_before_it_loads(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skill: str
) -> None:
    """OpenVLA and MolmoAct2 went on to the load, which may reach the Hub when we did not."""
    monkeypatch.setenv("OPENRAL_ALLOW_REMOTE_CODE", "1")
    monkeypatch.setenv("OPENRAL_QUANTIZATION_DTYPE", "bf16")
    source = f"hf://{_REPO}@{_CHECKED}"
    changes = {"weights_uri": source, "source_repo": source, "processors": None}
    family = load_rskill_manifest(f"rskills/{skill}").model_family
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    message = _load(str(family), _skill(tmp_path / "skill", skill, **changes))
    assert "could not be checked for weights of 8 bits" in message


def test_a_hub_that_does_not_answer_is_asked_once(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each description file missing from the cache took six attempts and 23 s."""
    source = f"{_REPO}@{_CHECKED}"
    assert _checkpoint_config(source) == (json.loads(_CONFIG), True)
    assert _checkpoint_config(source, file="adapter_config.json") == (None, True)
    use_hub("http://127.0.0.1:9", tmp_path / "hub", monkeypatch)
    start = time.monotonic()
    assert _checkpoint_config(source) == (json.loads(_CONFIG), True)
    assert _checkpoint_config(source, file="adapter_config.json") == (None, True)  # noted
    assert _checkpoint_config(source, file="processor_config.json") == (None, False)
    assert time.monotonic() - start < 5


def test_an_outage_installs_only_a_snapshot_known_to_be_whole(hub: FakeHub, tmp_path: Path) -> None:
    """An install is kept, so a part of the skill would stay after the Hub is back."""
    skill = Path("rskills/act-libero/rskill.yaml").read_bytes()
    hub.commits[_CHECKED] = {**hub.commits[_CHECKED], "rskill.yaml": skill}
    hub.moves_to = ""
    cache, registry = tmp_path / "hub", tmp_path / "rskills.json"

    def install() -> rSkill:
        manifest, path = rSkill.fetch_manifest(_REPO, cache_dir=cache)
        return rSkill.install_snapshot(
            _REPO, manifest, path, cache_dir=cache, registry_path=registry
        )

    for name in ("rskill.yaml", "model.safetensors"):  # no config.json
        hf_hub_download(_REPO, name, cache_dir=cache)
    hub.listing_status = 503
    with pytest.raises(ROSRuntimeError, match="503"):
        install()
    assert not registry.exists()
    hub.listing_status = 200
    snapshot_download(_REPO, cache_dir=cache)  # an earlier install: it leaves the file list
    hub.listing_status = 503
    assert (Path(install().local_dir) / "config.json").is_file()
    assert _REPO in registry.read_text()


def _act(folder: Path) -> dict[str, bytes]:
    """A real ACT checkpoint of 11 kB with its processors, and its statistics in the weights."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.act.processor_act import make_act_pre_post_processors
    from safetensors.torch import load_file, save_file

    sizes = {"observation.state": 8, "observation.environment_state": 2, "action": 7}
    kinds = (FeatureType.STATE, FeatureType.ENV, FeatureType.ACTION)
    features = {
        key: PolicyFeature(type=kind, shape=(size,))
        for (key, size), kind in zip(sizes.items(), kinds, strict=True)
    }
    config = ACTConfig(
        device="cpu",
        chunk_size=2,
        n_action_steps=1,
        dim_model=8,
        n_heads=1,
        dim_feedforward=8,
        n_encoder_layers=1,
        use_vae=False,
        pretrained_backbone_weights=None,
        input_features={key: value for key, value in features.items() if key != "action"},
        output_features={"action": features["action"]},
    )
    ACTPolicy(config).save_pretrained(folder)
    stats = {key: {"mean": torch.zeros(n), "std": torch.ones(n)} for key, n in sizes.items()}
    for processor in make_act_pre_post_processors(config, stats):
        processor.save_pretrained(folder)
    tensors = load_file(folder / "model.safetensors")
    for side, key in (("normalize_inputs", "observation.state"), ("unnormalize_outputs", "action")):
        for name, value in stats[key].items():
            tensors[f"{side}.buffer_{key.replace('.', '_')}.{name}"] = value
    save_file(tensors, folder / "model.safetensors")
    return {file.name: file.read_bytes() for file in folder.iterdir()}


@pytest.mark.parametrize(
    ("skill", "missing"),
    [
        ("act-libero", ""),
        ("act-libero", "config.json"),
        ("act-libero", "policy_preprocessor.json"),
        ("act-libero", "policy_preprocessor_step_3_normalizer_processor.safetensors"),
        ("act-libero", "policy_postprocessor_step_0_unnormalizer_processor.safetensors"),
        ("act-aloha", ""),
        ("act-aloha", "config.json"),
        ("act-aloha", "statistics"),
    ],
)
def test_a_policy_does_not_start_without_its_config_or_statistics(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skill: str, missing: str
) -> None:
    """Offline mode loads a cache without a file list as it is. ``act-aloha``: no ``processors``."""
    files = _act(tmp_path / "act")
    if missing == "statistics":
        tensors = load(files["model.safetensors"])
        files["model.safetensors"] = save({k: v for k, v in tensors.items() if "buffer" not in k})
    hub.commits[_CHECKED] = files
    hub.moves_to = ""
    changes: dict[str, Any] = {"weights_uri": f"hf://{_REPO}@{_CHECKED}"}
    if skill == "act-libero":
        changes["processors"] = _PROCESSORS
    reference = _skill(tmp_path / "skill", skill, **changes)
    for name in files:
        if name != missing:
            hf_hub_download(_REPO, name, revision=_CHECKED)
    hub.listing_status = 503
    hub.commits[_CHECKED] = {k: v for k, v in files.items() if k != missing}
    if not missing:  # an outage refuses even a whole one, since nothing says that it is
        assert "503" in _load("act", reference)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    if missing:
        # An offline read of one processor file does not name it; the whole cache loads, though.
        by_file = "processors" in changes and missing != "config.json"
        told = "cannot find the requested files" if by_file else missing
        assert (told if told != "statistics" else "no statistics") in _load("act", reference)
    else:
        env = _env("act", reference)
        assert POLICIES.get("act")(env) is not None


@pytest.mark.parametrize(
    ("present", "missing"),
    [
        (("video_preprocessor_config.json",), "lacks tokenizer.json"),
        (("video_preprocessor_config.json", "vocab.json"), "lacks tokenizer.json"),
        (("tokenizer.json", "preprocessor_config.json"), "lacks video_preprocessor_config.json"),
        (("tokenizer.json", "processor_config.json"), "lacks video_preprocessor_config.json"),
        (("vocab.json", "merges.txt", "video_preprocessor_config.json"), ""),
    ],
)
def test_topreward_needs_its_vocabulary_and_its_video_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, present: tuple[str, ...], missing: str
) -> None:
    """transformers loads both without an error and drops the text, or rescales the frames."""
    from openral_runner.backends.reward.topreward_reward import TOPRewardMonitor

    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    (tmp_path / "model.safetensors").write_bytes(_FP16)
    (tmp_path / "config.json").write_bytes(_CONFIG)
    for name in present:
        (tmp_path / name).write_text("{}")
    monitor = TOPRewardMonitor(model_id="topreward", weights_source=str(tmp_path), device="cpu")
    with pytest.raises(Exception) as caught:  # lerobot's own error when nothing is missing
        monitor.warm_up()
    if "needs lerobot" in str(caught.value):
        pytest.skip(str(caught.value))
    assert ("lacks" in str(caught.value)) == bool(missing)
    assert missing in str(caught.value)


@pytest.mark.parametrize(
    ("combined", "problem"),
    [
        ('{"video_processor": {"size": {"shortest_edge": 4096}}}', ""),
        ('{"video_processor": null}', "lacks video_preprocessor_config.json"),
        ('{"video_processor": {}}', "lacks video_preprocessor_config.json"),
        ("null", "lacks video_preprocessor_config.json"),
        ('{"video_processor": {', "cannot read .*processor_config.json"),
    ],
)
def test_a_combined_processor_file_counts_only_with_video_settings_in_it(
    tmp_path: Path, combined: str, problem: str
) -> None:
    """A ``null`` passed for the settings, and a cut-off file raised a bare ``JSONDecodeError``."""
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "processor_config.json").write_text(combined)
    if not problem:
        require_vlm_processor_files(str(tmp_path), what="the judge")
        return
    with pytest.raises(ROSConfigError, match=f"^the judge: .*{problem}.*Download the checkpoint"):
        require_vlm_processor_files(str(tmp_path), what="the judge")
