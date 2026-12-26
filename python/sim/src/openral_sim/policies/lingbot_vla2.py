r"""LingBot-VLA 2.0 policy adapter — auto-managed ZMQ sidecar.

Robbyant's LingBot-VLA 2.0 (``robbyant/lingbot-vla-v2-6b``, 6.38 B params,
Apache-2.0 code + weights) is a Qwen3-VL-4B backbone with a sparse-MoE
flow-matching action expert (10 denoising steps, 55-D unified state/action
vector, 30 Hz). Its reference inference path is the upstream
``lingbotvla`` package (https://github.com/robbyant/lingbot-vla-v2), a
VeOmni-derived training framework whose model class pulls in custom Triton
MoE kernels (``lingbotvla.ops.robby_moe`` / ``group_gemm``), ``flex_attention``,
and a hard pin on ``torch==2.8.0`` / ``transformers==4.57.3`` / ``triton==3.4.0``.

Why an out-of-process sidecar (not in-process, not vendored)
-----------------------------------------------------------
Mirrors ``openral_sim.policies.rldx``:

* **Dep stack cannot coexist.** ``lingbotvla`` pins ``torch==2.8.0`` +
  ``triton==3.4.0`` + ``transformers==4.57.3`` vs. the workspace's
  ``torch>=2.9`` / ``transformers>=5`` (CLAUDE.md §3); force-installing would
  clobber smolvla/pi05/ACT/GR00T. The boot helper overrides the torch half
  to 2.9.1/triton 3.5.1 (torch 2.8.0 publishes no linux-aarch64 ``cu128``
  wheel, see ``docs/reference/aarch64-support.md``), but
  ``transformers==4.57.3`` still can't coexist, so the sidecar stays
  out-of-process regardless.
* **Vendoring is intractable.** ~6 kLOC of tightly coupled model code
  (``modeling_lingbot_vla_v2`` + ``qwen2_action_expert`` + ``qwen3vl_in_vla``
  + ``flex_attention``) plus ``lingbotvla/ops`` Triton kernels and a
  ``sys.path``-based layout.
* **No ``config.json`` architecture in the HF release.** It's a 31-byte
  ``{"vlm_family":"qwen3_vl"}`` stub; real architecture dims live in
  ``configs/vla/robotwin/robotwin.yaml``, owned by the sidecar's repo
  checkout. No ``trust_remote_code`` escape.

So the sidecar runs the upstream ``LingbotVLAv2Server`` in its own py3.12 +
torch-2.9.1 venv and answers ``ping`` / ``reset`` / ``get_action`` over ZMQ +
msgpack. The boot helper ``tools/lingbot_vla2_sidecar.py`` (openral
interpreter) auto-provisions the clone + venv on first use, then execs
``tools/_lingbot_vla2_server.py`` (sidecar venv) — the same two-file
boot/server split as the qwen-vlm sidecar.

Observation / action contract (verified against the upstream configs)
---------------------------------------------------------------------
The default embodiment is ``robotwin`` (dual-arm Agilex Cobot Magic), the only
robot config shipped upstream (``configs/robot_configs/robotwin.yaml`` +
``assets/norm_stats/robotwin.json``):

* **3 cameras**, VLA slots renamed onto the upstream origin keys
  ``cam_high`` / ``cam_left_wrist`` / ``cam_right_wrist`` by the rSkill's
  ``image_preprocessing.aliases`` (model-space
  ``camera_top`` / ``camera_wrist_left`` / ``camera_wrist_right``), HWC uint8,
  resized to 256×256 by the server's ``FeatureTransform``.
* **14-D proprio state**: ``[arm_l(6) grip_l(1) arm_r(6) grip_r(1)]``, padded to
  the model's 55-D unified vector server-side.
* **Action chunk**: the server returns unnormalized ``action.arm.position(12)``
  + ``action.effector.position(2)`` per step; the sidecar flattens them (in that
  key order) to a ``(chunk, 14)`` array under ``"action"``. This adapter replays
  one 14-D step per ``step``, refilling from the sidecar when the queue
  drains.

Quantization: the 8 GB-class dev GPU cannot hold the 6.38 B model (fp32 25.5 GB
/ bf16 12.8 GB), so the sidecar NF4-quantizes the Qwen3-VL backbone and keeps
the MoE expert in bf16 (``--quantization nf4``, the default); ``none`` (request
``bf16``) for ≥16 GB cards.
"""

from __future__ import annotations

import os
import sys
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core.exceptions import ROSConfigError
from openral_observability import inference_span
from openral_rskill._vla_core import (
    checkpoint_image_keys,
    manifest_camera_slots,
    resolve_camera_keys,
    resolve_image_preprocessing,
)

from openral_sim._quantization import (
    finish_sidecar_check,
    resolve_quant_plan,
    sidecar_quant_token,
)
from openral_sim._sidecar_common import sidecar_options_key, sidecar_port_for_key
from openral_sim.registry import POLICIES
from openral_sim.sidecar import SidecarClient

if TYPE_CHECKING:
    from openral_core import RSkillManifest, SimEnvironment, VLASpec

    from openral_sim.rollout import Observation

_log = structlog.get_logger(__name__)

_DEFAULT_MODEL_ID = "robbyant/lingbot-vla-v2-6b"
# LingBot-VLA 1.0 (4B) RoboTwin post-train — the ``lingbot_vla`` (v1) policy.
_DEFAULT_MODEL_ID_V1 = "robbyant/lingbot-vla-4b-posttrain-robotwin"
_DEFAULT_ROBO_NAME = "robotwin"
# Upstream FeatureTransform origin image keys: the wire contract the sidecar
# accepts. Which slot feeds which key is the manifest's image_preprocessing
# (``input_template: "{cam}"`` + slot-keyed ``aliases``), checked against this set.
_LINGBOT_IMAGE_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
_LINGBOT_STATE_DIM = 14
# Action chunk is rank-2: (chunk_len, action_dim).
_CHUNK_RANK_2D = 2
# 30 Hz policy; the upstream RoboTwin deploy replays a 25-step slice of the
# 50-step predicted chunk before replanning (``--use_length 25``).
_DEFAULT_REPLAN_STEPS = 25

_PORT_MIN = 20_000
_PORT_MAX = 39_999
_DEFAULT_TIMEOUT_MS = 120_000
_DEFAULT_BOOT_TIMEOUT_S = 1200.0  # first boot clones the repo + builds a torch-2.9 venv


def _opt_int(value: object, default: int) -> int:
    """Coerce a ``vla.extra`` value (typed ``object``) to int, else ``default``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def _policy_default_port(
    model_id: str,
    robo_name: str,
    variant: str,
    quantization: str,
    options: Mapping[str, Any] | None = None,
) -> int:
    """Deterministically map (variant, model, embodiment, precision) to a default sidecar port.

    Two runs of the same checkpoint + embodiment + precision share one sidecar;
    distinct ones land on distinct ports so they never meet each other's server. ``options``
    is what else the sidecar was started with (device, attention).
    See ``sidecar_port_for_key`` for the shared derivation.
    """
    return sidecar_port_for_key(
        sidecar_options_key(f"lingbot_{variant}|{model_id}|{robo_name}|{quantization}", options),
        port_min=_PORT_MIN,
        port_max=_PORT_MAX,
    )


def _resolve_camera_io(
    manifest: RSkillManifest | None,
    extra: dict[str, Any],
    scene_cameras: list[str] | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve ``(slots, sidecar image keys)`` for the three LingBot views.

    Slots come from ``resolve_camera_keys`` (default: the manifest's declared
    slots); each slot's wire key is the manifest's ``image_preprocessing``
    (``input_template`` over ``aliases``). The keys must be exactly
    ``_LINGBOT_IMAGE_KEYS`` — the sidecar has no other views.

    Raises:
        ROSConfigError: Fewer than three slots, or the aliases do not map
            them onto ``cam_high`` / ``cam_left_wrist`` / ``cam_right_wrist``.
    """
    slots = resolve_camera_keys(
        manifest, extra, scene_cameras=scene_cameras, default=manifest_camera_slots(manifest)
    )[: len(_LINGBOT_IMAGE_KEYS)]
    keys = checkpoint_image_keys(resolve_image_preprocessing(manifest, extra), slots)
    if sorted(keys) != sorted(_LINGBOT_IMAGE_KEYS):
        raise ROSConfigError(
            f"lingbot needs slots mapped onto {_LINGBOT_IMAGE_KEYS}; slots {slots} map to "
            f"{keys}. Declare image_preprocessing.input_template '{{cam}}' and slot-keyed "
            "aliases (camera1: cam_high, ...) in the rSkill manifest."
        )
    return slots, keys


def _resolve_model_id(
    spec: VLASpec, extra: dict[str, Any], default_model_id: str = _DEFAULT_MODEL_ID
) -> str:
    """Resolve the HF id / local dir / manifest ``weights_uri`` to hand the sidecar.

    Precedence (first hit wins), mirroring the rldx adapter's ``_resolve_model_id``:

    1. ``vla.extra.model_id`` — explicit override (a local checkpoint dir or a
       bare HF repo id), used by the sim test to point at a local ckpt.
    2. the rSkill manifest's ``weights_uri`` (``hf://<repo>@<sha>``) — the
       canonical path once the policy is packaged as an rSkill. Threaded through
       verbatim; the sidecar's ``_resolve_checkpoint`` strips ``hf://`` and splits
       the ``@`` revision (``resolve_rskill_repo_revision`` convention).
    3. ``spec.weights_uri`` when the operator supplied a bare ``hf://`` directly.
    4. the upstream fp32 default (``default_model_id``, per variant).
    """
    override = extra.get("model_id")
    if override:
        return str(override)
    from openral_sim.policies._policy_loading import load_manifest_for_spec

    manifest = load_manifest_for_spec(spec)
    candidate = str(getattr(manifest, "weights_uri", "") or "") if manifest else ""
    if candidate.startswith("hf://"):
        return candidate
    spec_uri = str(getattr(spec, "weights_uri", "") or "")
    if spec_uri.startswith("hf://"):
        return spec_uri
    return default_model_id


def _loaded_checkpoint(model_id: str, env_prefix: str) -> str:
    """The checkpoint the sidecar opens: a ``<env_prefix>_CKPT`` folder wins over ``model_id``.

    The same rule as ``_opened_checkpoint`` in ``tools/_lingbot_vla2_server.py``, so the
    quantization check reads the weights that are loaded, and a running sidecar that opened
    another checkpoint is not used: every reply names what it opened.
    """
    for folder in (os.environ.get(f"{env_prefix}_CKPT"), model_id):
        if folder and Path(folder).expanduser().is_dir():
            return str(Path(folder).expanduser().absolute())
    return model_id


def _locate_sidecar_script() -> Path:
    """Find ``tools/lingbot_vla2_sidecar.py`` (the boot helper) relative to the repo.

    The boot helper runs under the openral interpreter (``sys.executable``)
    so it can import ``openral_sim._sidecar_common``; it clones the upstream
    repo + builds the torch-2.9 venv on first use, then execs the server. The
    venv itself no longer needs to exist when this adapter is constructed —
    provisioning is the boot helper's job (escape hatch:
    ``OPENRAL_LINGBOT_VLA2_SIDECAR_PYTHON`` to reuse a prebuilt interpreter).
    """
    override = os.environ.get("OPENRAL_LINGBOT_VLA2_SIDECAR_SCRIPT")
    if override:
        p = Path(override).expanduser().resolve()
        if not p.is_file():
            raise ROSConfigError(f"OPENRAL_LINGBOT_VLA2_SIDECAR_SCRIPT={override!r} is not a file.")
        return p
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "tools" / "lingbot_vla2_sidecar.py"
        if candidate.is_file():
            return candidate
    raise ROSConfigError(
        f"Could not locate tools/lingbot_vla2_sidecar.py upwards from {here}. "
        "Set OPENRAL_LINGBOT_VLA2_SIDECAR_SCRIPT to its absolute path."
    )


@dataclass
class _LingBotVla2Adapter:
    """``PolicyAdapter`` proxying the LingBot-VLA 2.0 sidecar.

    Predicts a full action chunk on the sidecar and replays one 16-D step per
    ``step``; the queue refills (a new sidecar inference) when it drains.
    """

    spec: VLASpec
    device: str
    _client: SidecarClient
    _camera_keys: tuple[str, ...]
    # Sidecar image key per ``_camera_keys`` slot (see ``_resolve_camera_io``).
    _image_keys: tuple[str, ...] = _LINGBOT_IMAGE_KEYS
    _replan_steps: int = _DEFAULT_REPLAN_STEPS
    _queue: deque[NDArray[np.float32]] = field(default_factory=deque)
    _last_input: NDArray[np.uint8] | None = field(default=None)

    def reset(self) -> None:
        self._queue.clear()
        self._client.call("reset", {"robo_name": _DEFAULT_ROBO_NAME})

    def step(self, observation: Observation, instruction: str) -> NDArray[np.float32]:
        if not self._queue:
            self._refill(observation, instruction)
        return np.asarray(self._queue.popleft(), dtype=np.float32)

    def last_input_frame(self) -> NDArray[np.uint8] | None:
        return None if self._last_input is None else self._last_input.copy()

    def close(self) -> None:
        self._client.shutdown()

    def _refill(self, observation: Observation, instruction: str) -> None:
        images = observation.get("images", {})
        payload_images: dict[str, NDArray[np.uint8]] = {}
        for lingbot_key, scene_key in zip(self._image_keys, self._camera_keys, strict=True):
            img = images.get(scene_key)
            if img is None:
                raise ROSConfigError(
                    f"lingbot_vla2 expected camera {scene_key!r} on the observation; "
                    f"scene provides {list(images)}."
                )
            arr = np.asarray(img, dtype=np.uint8)
            payload_images[lingbot_key] = arr
            if lingbot_key == "cam_high":
                self._last_input = arr

        state = observation.get("state")
        if state is None:
            raise ROSConfigError("lingbot_vla2 requires a 14-D proprio `state` on the observation.")
        state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
        if state_arr.shape[0] != _LINGBOT_STATE_DIM:
            raise ROSConfigError(
                f"lingbot_vla2 robotwin expects a {_LINGBOT_STATE_DIM}-D state "
                f"(arm_l6+grip1+arm_r6+grip1), got {state_arr.shape[0]}-D."
            )

        with inference_span(kind="foreground", engine="sidecar"):
            reply = self._client.call(
                "get_action",
                {
                    "observation": {
                        "images": payload_images,
                        "state": state_arr,
                        "task": instruction,
                    }
                },
            )
        chunk = np.asarray(self._client.require(reply, "action"), dtype=np.float32)
        if chunk.ndim != _CHUNK_RANK_2D:
            raise ROSConfigError(
                f"lingbot_vla2 sidecar returned action of shape {chunk.shape}; expected 2-D."
            )
        for action in chunk[: self._replan_steps]:
            self._queue.append(np.asarray(action, dtype=np.float32))


def _build_lingbot(env_cfg: SimEnvironment, *, variant: str) -> _LingBotVla2Adapter:
    """Build a LingBot-VLA adapter behind its auto-managed ZMQ sidecar.

    ``variant`` selects the model family: ``v2`` (6B Qwen3-VL MoE) or ``v1`` (4B
    Qwen2.5-VL dense expert / posttrain-robotwin). Both share the transport, obs
    contract, and adapter; only the sidecar's repo + venv + server variant differ.

    Cameras: slots via ``resolve_camera_keys``, renamed to the sidecar's
    views by the manifest ``image_preprocessing`` (see ``_resolve_camera_io``).
    YAML knobs (``vla.extra``): ``model_id``, ``robo_name``,
    ``device`` (``cuda`` default / ``cpu``), ``attn`` (v2 ``sdpa`` / v1
    ``eager``), ``port``, ``auto_spawn``; replay cadence is ``n_action_steps``
    (``resolve_n_action_steps``). Quantization comes
    from the shared resolver (``$OPENRAL_QUANTIZATION_DTYPE`` > ``vla.quantization``
    > ``vla.extra.dtype`` > manifest ``quantization.dtype`` > ``nf4``); ``bf16``
    maps to the sidecar's unquantized ``none`` mode. Environment overrides use the
    variant prefix (``OPENRAL_LINGBOT_VLA2_*`` for v2, ``OPENRAL_LINGBOT_VLA_*``
    for v1): ``{CKPT,DEVICE,ATTN,PORT,TIMEOUT_MS,AUTO_SPAWN}``. ``device=cpu`` runs
    the model in bf16 on the CPU (NF4 needs CUDA, so pair it with
    ``OPENRAL_QUANTIZATION_DTYPE=bf16``), freeing the GPU for a co-resident
    SAPIEN sim on an 8 GB card; pair it with a raised ``TIMEOUT_MS``.
    """
    from openral_rskill._vla_core import resolve_n_action_steps

    from openral_sim.policies._policy_loading import load_manifest_for_spec, require_known_license

    env_prefix = "OPENRAL_LINGBOT_VLA2" if variant == "v2" else "OPENRAL_LINGBOT_VLA"
    default_model_id = _DEFAULT_MODEL_ID if variant == "v2" else _DEFAULT_MODEL_ID_V1
    default_attn = "sdpa" if variant == "v2" else "eager"

    spec = env_cfg.vla
    extra = dict(spec.extra or {})

    model_id = _resolve_model_id(spec, extra, default_model_id)
    robo_name = str(extra.get("robo_name") or _DEFAULT_ROBO_NAME)
    asked = _loaded_checkpoint(model_id, env_prefix)
    require_known_license(
        asked,
        load_manifest_for_spec(spec),
        what=f"lingbot ({env_prefix}_CKPT / vla.extra.model_id)",
    )
    plan = resolve_quant_plan(spec, load_manifest_for_spec(spec), default="nf4", checkpoint=asked)
    plan = finish_sidecar_check(plan, what=f"LingBot-VLA {variant}")
    quantization = sidecar_quant_token(
        plan,
        frozenset({"none", "nf4"}),
        "lingbot_vla2" if variant == "v2" else "lingbot_vla",
    )
    opened = asked
    if plan.weights not in (None, asked):
        # A branch or no revision: the sidecar loads the commit that was checked.
        opened = model_id = str(plan.weights)
    attn = str(os.environ.get(f"{env_prefix}_ATTN") or extra.get("attn", default_attn)).lower()
    # Inference device. ``cpu`` runs the model in bf16 on the CPU (NF4 needs
    # CUDA), freeing the GPU for a co-resident SAPIEN sim on an 8 GB card — at a
    # large latency cost, so pair it with a raised timeout below.
    device = str(os.environ.get(f"{env_prefix}_DEVICE") or extra.get("device", "cuda")).lower()
    replan_steps = resolve_n_action_steps(
        load_manifest_for_spec(spec), extra, default=_DEFAULT_REPLAN_STEPS
    )
    camera_keys, image_keys = _resolve_camera_io(
        load_manifest_for_spec(spec), extra, getattr(env_cfg.scene, "cameras", None)
    )
    # A single CPU forward runs to minutes, far past the GPU-tuned default; let the
    # operator raise the REQ recv timeout so a slow (but live) CPU chunk is not
    # read as a dead sidecar.
    timeout_ms = _opt_int(os.environ.get(f"{env_prefix}_TIMEOUT_MS"), _DEFAULT_TIMEOUT_MS)

    host = "127.0.0.1"
    port_env = os.environ.get(f"{env_prefix}_PORT")
    # v1 runs with eager attention, whatever it is asked for.
    options = {"device": device, "attn": "eager" if variant == "v1" else attn}
    port = (
        int(port_env)
        if port_env
        else _opt_int(
            extra.get("port"),
            _policy_default_port(model_id, robo_name, variant, quantization, options),
        )
    )
    auto_spawn = os.environ.get(f"{env_prefix}_AUTO_SPAWN", "1") != "0"

    # Launch the boot helper with the OPENRAL interpreter (it imports
    # openral_sim._sidecar_common to auto-provision the clone + torch-2.9 venv,
    # then execs tools/_lingbot_vla2_server.py --variant inside that venv).
    # PYTHONPATH is stripped by SidecarClient._spawn; expandable_segments is
    # re-set by the boot helper's make_isolated_env.
    launch_argv = [
        sys.executable,
        str(_locate_sidecar_script()),
        "--model",
        model_id,
        "--robo-name",
        robo_name,
        "--quantization",
        quantization,
        "--device",
        device,
        "--attn",
        attn,
        "--variant",
        variant,
        "--host",
        host,
        "--port",
        str(port),
    ]

    client = SidecarClient(
        name=f"lingbot-{variant}",
        host=host,
        port=port,
        timeout_ms=timeout_ms,
        boot_timeout_s=_DEFAULT_BOOT_TIMEOUT_S,
        launch_argv=launch_argv,
        auto_spawn=auto_spawn,
        hint=f"Set {env_prefix}_PORT or vla.extra.port.",
        expected_identity={
            "model": opened.removeprefix("hf://"),
            "robo_name": robo_name,
            "variant": variant,
            "quantization": quantization,
            **options,
        },
    )
    _log.info("lingbot_connecting", variant=variant, model=model_id, robo_name=robo_name, port=port)
    client.connect()
    return _LingBotVla2Adapter(
        spec=spec,
        device=device,
        _client=client,
        _camera_keys=camera_keys,
        _image_keys=image_keys,
        _replan_steps=replan_steps,
    )


@POLICIES.register(
    "lingbot_vla2",
    install_groups=("lingbot",),
    required_imports=("zmq", "msgpack"),
)
def _build_lingbot_vla2(env_cfg: SimEnvironment) -> _LingBotVla2Adapter:
    """LingBot-VLA 2.0 (6B Qwen3-VL MoE) — see ``_build_lingbot``."""
    return _build_lingbot(env_cfg, variant="v2")


@POLICIES.register(
    "lingbot_vla",
    install_groups=("lingbot",),
    required_imports=("zmq", "msgpack"),
)
def _build_lingbot_vla(env_cfg: SimEnvironment) -> _LingBotVla2Adapter:
    """LingBot-VLA 1.0 (4B Qwen2.5-VL dense expert / posttrain-robotwin).

    Same obs contract + adapter as v2; the sidecar loads the V1 repo + venv and
    runs ``tools/_lingbot_vla2_server.py --variant v1``. See ``_build_lingbot``.
    """
    return _build_lingbot(env_cfg, variant="v1")
