r"""3D Diffuser Actor policy adapter — RLBench keyframe inference via a sidecar.

3D Diffuser Actor (Ke et al., 2024, arXiv:2402.10885, MIT) predicts
end-effector keyposes for RLBench by diffusion. Its released PerAct 18-task
checkpoint pins an older stack (the ``MohitShridhar/RLBench@peract`` fork + CLIP
+ an Ada-compatible torch build) incompatible with the openral py3.12 workspace,
so — like the RLDX-1 adapter (``openral_sim.policies.rldx``) — it runs in its
own venv as a long-lived process driven over ZMQ. This module is the **openral
side**: a ``PolicyAdapter`` that marshals each observation to the sidecar
(``tools/rlbench_3dda_sidecar.py``) and returns the 8-D keyframe the RLBench
scene backend executes.

Selected by the rSkill manifest ``model_family: "diffuser_actor"``.

The action is an 8-D keyframe ``[x y z qx qy qz qw gripper_open]`` consumed by
``openral_sim.backends.rlbench`` (whose sidecar plans+executes it). The policy
keeps a 3-step observation history server-side, so this adapter is thin.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core.exceptions import ROSConfigError
from openral_observability import inference_span

from openral_sim._quantization import require_supported_dtype, resolve_quant_plan
from openral_sim._sidecar_common import (
    alloc_conf_var,
    default_expandable_segments,
    sidecar_options_key,
    venv_torch_version,
)
from openral_sim.policies._policy_loading import require_known_license
from openral_sim.registry import POLICIES
from openral_sim.sidecar import SidecarClient

if TYPE_CHECKING:
    from openral_core import RSkillManifest, SimEnvironment, VLASpec

    from openral_sim.rollout import Observation

_SIDECAR_PYTHON_ENV = "OPENRAL_RLBENCH_SIDECAR_PYTHON"
_SIDECAR_SCRIPT_ENV = "OPENRAL_RLBENCH_3DDA_SIDECAR_SCRIPT"
_REPO_ENV = "OPENRAL_3DDA_REPO"
_CKPT_ENV = "OPENRAL_3DDA_CHECKPOINT"
_INSTR_ENV = "OPENRAL_3DDA_INSTRUCTIONS"
_BOUNDS_ENV = "OPENRAL_3DDA_BOUNDS"
_CKPT_FILE = "diffuser_actor_peract.pth"

log = structlog.get_logger(__name__)

_RLBENCH_VENV = Path.home() / ".cache" / "openral" / "rlbench-policy" / ".venv"
_DEFAULT_REPO = Path.home() / ".cache" / "openral" / "policy-src" / "3d_diffuser_actor"
_PORT_MIN = 21_500
_PORT_MAX = 21_999
_DEFAULT_TIMEOUT_MS = 120_000
_DEFAULT_BOOT_TIMEOUT_S = 300.0


def _policy_default_port(rlbench_task: str, variation: int, options: Mapping[str, Any]) -> int:
    key = sidecar_options_key(f"3dda|{rlbench_task}|{variation}", options).encode()
    digest = int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
    return _PORT_MIN + (digest % (_PORT_MAX - _PORT_MIN))


def _opt_int(value: object, default: int) -> int:
    """Coerce a ``backend_options`` value (typed ``object``) to int, else default."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def _resolve_file(env_name: str, default: Path, what: str) -> Path:
    override = os.environ.get(env_name)
    p = Path(override).expanduser() if override else default
    if not p.exists():
        raise ROSConfigError(f"3D Diffuser Actor {what} not found at {p}. Set {env_name}.")
    return p


def _resolve_checkpoint(manifest: RSkillManifest) -> Path:
    """The PerAct checkpoint at the manifest's pinned ``weights_uri`` revision.

    ``OPENRAL_3DDA_CHECKPOINT`` overrides it with a local file; that bypasses the
    pin, so it is logged.
    """
    if os.environ.get(_CKPT_ENV):
        path = _resolve_file(_CKPT_ENV, Path(), "checkpoint")
        require_known_license(str(path), manifest, what=f"diffuser_actor ({_CKPT_ENV})")
        log.warning("diffuser_actor.checkpoint_override", path=str(path), bypasses_pin=True)
        return path
    uri = manifest.weights_uri or ""
    if not uri.startswith("hf://"):
        raise ROSConfigError(
            f"3D Diffuser Actor needs an hf:// weights_uri or {_CKPT_ENV}, got {uri!r}."
        )
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from openral_rskill import hf_download_cached_first, split_repo_revision

    repo, revision = split_repo_revision(uri.removeprefix("hf://"))
    return Path(
        hf_download_cached_first(
            hf_hub_download,
            LocalEntryNotFoundError,
            repo_id=repo,
            filename=_CKPT_FILE,
            revision=revision,
        )
    )


@dataclass
class _Diffuser3DActorAdapter:
    """``PolicyAdapter`` proxying the 3D Diffuser Actor policy sidecar."""

    spec: VLASpec
    device: str
    _client: SidecarClient
    _last_input: NDArray[np.uint8] | None = field(default=None)

    def reset(self) -> None:
        self._client.call("reset")

    def step(self, observation: Observation, instruction: str) -> NDArray[np.float32]:
        images = {
            k: np.asarray(v, dtype=np.uint8) for k, v in observation.get("images", {}).items()
        }
        if images:
            self._last_input = next(iter(images.values()))
        payload = {
            "observation": {
                "images": images,
                "point_clouds": {
                    k: np.asarray(v, dtype=np.float32)
                    for k, v in observation.get("point_clouds", {}).items()
                },
                "gripper_pose": np.asarray(observation["gripper_pose"], dtype=np.float32),
                "gripper_open": float(observation.get("gripper_open", 1.0)),
                "instruction": instruction,
            }
        }
        with inference_span(kind="single", engine="sidecar"):
            reply = self._client.call("get_action", payload)
        return np.asarray(self._client.require(reply, "action"), dtype=np.float32).reshape(-1)

    def last_input_frame(self) -> NDArray[np.uint8] | None:
        return None if self._last_input is None else self._last_input.copy()

    def close(self) -> None:
        self._client.shutdown()


def _sidecar_python() -> Path:
    override = os.environ.get(_SIDECAR_PYTHON_ENV)
    if override:
        p = Path(override).expanduser()
        if not p.is_file():
            raise ROSConfigError(f"{_SIDECAR_PYTHON_ENV}={override!r} is not a file.")
        return p
    default = _RLBENCH_VENV / "bin" / "python"
    if default.is_file():
        return default
    raise ROSConfigError(
        "3D Diffuser Actor sidecar venv not found. It shares the rlbench-policy "
        f"py3.10 venv. Provision it and set {_SIDECAR_PYTHON_ENV}."
    )


def _locate_sidecar_script() -> Path:
    override = os.environ.get(_SIDECAR_SCRIPT_ENV)
    if override:
        p = Path(override).expanduser().resolve()
        if not p.is_file():
            raise ROSConfigError(f"{_SIDECAR_SCRIPT_ENV}={override!r} is not a file.")
        return p
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "tools" / "rlbench_3dda_sidecar.py"
        if candidate.is_file():
            return candidate
    raise ROSConfigError(
        f"Could not locate tools/rlbench_3dda_sidecar.py upwards from {here}. Set "
        f"{_SIDECAR_SCRIPT_ENV} to its absolute path."
    )


@POLICIES.register(
    "diffuser_actor",
    install_groups=("rlbench",),
    required_imports=("zmq", "msgpack"),
    install_note=(
        "The policy + the CoppeliaSim/PyRep RLBench env run in "
        "tools/rlbench_*_sidecar.py's own externally-provisioned Python 3.10 venv."
    ),
)
def _build_diffuser_actor(env_cfg: SimEnvironment) -> _Diffuser3DActorAdapter:
    """Build the 3D Diffuser Actor adapter behind the policy sidecar.

    Reads the RLBench task + variation from ``scene.backend_options`` (the policy
    needs them to select the matching CLIP instruction embedding); resolves the
    sidecar venv + 3DDA repo + checkpoint/instructions/bounds (externally
    provisioned); spawns the sidecar and connects.
    """
    from openral_rskill.loader import rSkill

    from openral_sim.policies._policy_loading import load_manifest_for_spec

    manifest = load_manifest_for_spec(env_cfg.vla)
    # The sidecar runs the checkpoint in fp32 and takes no precision flag.
    require_supported_dtype(
        resolve_quant_plan(
            env_cfg.vla,
            manifest,
            checkpoint=os.environ.get(_CKPT_ENV) or getattr(manifest, "weights_uri", None),
        ),
        frozenset({"fp32"}),
        "diffuser_actor",
    )
    repo = _resolve_file(_REPO_ENV, _DEFAULT_REPO, "repo checkout")
    if manifest is None:
        raise ROSConfigError(
            "diffuser_actor needs a bare rSkill reference in weights_uri, got "
            f"{env_cfg.vla.weights_uri!r}."
        )
    checkpoint = _resolve_checkpoint(manifest)
    # The sidecar loads the checkpoint itself, so the resolver's provenance gate
    # (OPENRAL_REQUIRE_SIGNED_SKILLS) must run here.
    rSkill._check_provenance(manifest, source=str(checkpoint))
    instructions = _resolve_file(
        _INSTR_ENV,
        Path.home()
        / ".cache/openral/rlbench-policy/instructions/instructions/peract/instructions.pkl",
        "instructions.pkl",
    )
    bounds = _resolve_file(
        _BOUNDS_ENV, repo / "tasks" / "18_peract_tasks_location_bounds.json", "bounds json"
    )

    opts = env_cfg.scene.backend_options
    rlbench_task = str(opts.get("rlbench_task") or "")
    if not rlbench_task:
        raise ROSConfigError(
            "diffuser_actor policy requires the rlbench scene's "
            "backend_options.rlbench_task to select the instruction embedding."
        )
    variation = _opt_int(opts.get("variation"), 0)
    image_size = int(env_cfg.scene.observation_height)
    host = "127.0.0.1"
    options = {
        "image_size": image_size,
        "instructions": str(instructions),
        "bounds": str(bounds),
    }
    port = _opt_int(opts.get("policy_port"), _policy_default_port(rlbench_task, variation, options))
    auto_spawn = os.environ.get("OPENRAL_RLBENCH_AUTO_SPAWN", "1") != "0"

    sidecar_python = _sidecar_python()
    # torch renamed this var in 2.9 (PYTORCH_CUDA_ALLOC_CONF -> PYTORCH_ALLOC_CONF)
    # and warns on every boot when the old spelling is present; resolve it from
    # the sidecar venv's actual torch rather than hardcoding a name.
    alloc_env: dict[str, str] = {}
    default_expandable_segments(
        alloc_env, var=alloc_conf_var(venv_torch_version(sidecar_python.parent.parent))
    )
    launch_argv = [
        "env",
        *(f"{k}={v}" for k, v in alloc_env.items()),
        str(sidecar_python),
        str(_locate_sidecar_script()),
        "--repo",
        str(repo),
        "--checkpoint",
        str(checkpoint),
        "--instructions",
        str(instructions),
        "--bounds",
        str(bounds),
        "--rlbench-task",
        rlbench_task,
        "--variation",
        str(variation),
        "--image-size",
        str(image_size),
        "--host",
        host,
        "--port",
        str(port),
    ]

    client = SidecarClient(
        name="rlbench-3dda",
        host=host,
        port=port,
        timeout_ms=_DEFAULT_TIMEOUT_MS,
        boot_timeout_s=_DEFAULT_BOOT_TIMEOUT_S,
        launch_argv=launch_argv,
        auto_spawn=auto_spawn,
        hint="Set scene.backend_options.policy_port.",
        expected_identity={
            "model": "3d_diffuser_actor",
            "checkpoint": str(checkpoint),
            "task": rlbench_task,
            "variation": variation,
            **options,
        },
    )
    client.connect()
    device = "cuda"
    return _Diffuser3DActorAdapter(spec=env_cfg.vla, device=device, _client=client)
