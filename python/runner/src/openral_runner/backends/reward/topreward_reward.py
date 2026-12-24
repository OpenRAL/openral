"""In-process TOPReward reward monitor (``reward.backend: "topreward"``).

TOPReward (arXiv 2602.19313) is a **zero-shot** reward: it asks an off-the-shelf
Qwen3-VL VLM ``P("True" | video, instruction)`` and reads the token log-prob as
the signal. Unlike Robometer this needs **no fine-tuned checkpoint and no ZMQ
sidecar** — lerobot's stock ``TOPRewardModel`` loads the checkpoint the rSkill
names for its resolved dtype (ADR-0139): the upstream Qwen3-VL-4B-Instruct at
bf16 on open, or the int4 variant's pre-quantized NF4 pack 4-bit directly under
OpenRAL Pro, and runs in the node's own process (transformers 5.x).

``TOPRewardMonitor`` mirrors
``RobometerInProcessReward``'s
``score`` / ``assess`` / ``close`` surface, so ``reward_monitor_node`` and the
Reasoner's ``query_task_progress`` path consume it unchanged. The clip-level
scalar becomes a **per-frame** series via the same prefix sweep + per-window
min-max normalization used by lerobot's offline TOPReward labeler.

Nothing here imports torch / transformers at module load; the model is built
lazily on the first ``TOPRewardMonitor.score``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog
from openral_core import RSkillManifest
from openral_core.exceptions import ROSConfigError
from openral_rskill.loader import check_deployment_license
from openral_rskill.quantization_gate import (
    manifest_weights_source,
    require_pro_for_checkpoint,
    runtime_dtype_for_manifest,
)

if TYPE_CHECKING:
    from torch import Tensor

    from openral_runner.backends.reward.frame_source import Frame

log = structlog.get_logger(__name__)

# Card, preview media and eval JSONs in an rSkill repo the reward model never reads.
_SNAPSHOT_IGNORE = ["*.md", "media/*", "eval/*"]


def _snapshot_dir(repo: str, revision: str | None) -> str:
    """The repo's snapshot at ``revision`` as a local dir (model files only), or the folder.

    lerobot loads ``vlm_name`` with no ``revision=``, so a pin is honoured by
    handing it this directory instead of the repo id. No ``local_files_only``
    shortcut online: it returns a snapshot dir that exists even when only some
    files were cached, which would hand lerobot a directory without the weights.
    Offline it is the only lookup there is: huggingface_hub 1.33+ otherwise lists
    the repo tree for a sha pin and raises on a cache written before tree
    listings were cached.
    """
    from openral_rskill import local_snapshot_dir  # noqa: PLC0415

    return local_snapshot_dir(repo, revision=revision, ignore_patterns=_SNAPSHOT_IGNORE)


class TOPRewardMonitor:
    """In-process TOPReward scorer with the reward-monitor ``score``/``assess`` API."""

    def __init__(
        self,
        *,
        model_id: str,
        weights_source: str,
        success_threshold: float = 0.8,
        max_frames: int = 8,
        num_samples: int = 6,
        fps: float = 2.0,
        device: str = "cuda",
    ) -> None:
        """Store config; the VLM is loaded lazily on first ``score``.

        Args:
            model_id: Manifest name (for logs).
            weights_source: HF repo id (``repo@sha``) / local dir of the checkpoint
                (``weights_uri_for(dtype)`` with the ``hf://`` prefix stripped): bf16
                upstream weights, or an NF4 pack that loads 4-bit from its config.
            success_threshold: Manifest ``reward.success_threshold`` — the
                advisory bar stamped on ``succeeded`` in ``assess``.
            max_frames: Frames per forward (each prefix is tail-cropped to this),
                to bound the Qwen3-VL activation on an 8 GB GPU.
            num_samples: Prefix-sweep anchor count (forwards per ``score``);
                traded off against the S2 latency budget.
            fps: Frames-per-second metadata for the Qwen video processor.
            device: Torch device for the model.
        """
        self._model_id = model_id
        self._weights_source = weights_source
        self._success_threshold = float(success_threshold)
        self._max_frames = int(max_frames)
        self._num_samples = int(num_samples)
        self._fps = float(fps)
        self._device = device
        self._model: Any = None
        self._encoder: Any = None
        self._min_clip_frames = 1

    def warm_up(self) -> None:
        """Load the VLM now rather than on the first score."""
        self._ensure_ready()

    def _ensure_ready(self) -> None:
        """Load lerobot's stock TOPRewardModel (bf16, or 4-bit from a pack) + encoder once."""
        if self._model is not None:
            return
        self._weights_source = require_pro_for_checkpoint(
            self._weights_source, what=f"rSkill {self._model_id!r}"
        ).source
        # expandable_segments must precede the first CUDA alloc (8 GB NF4 fit);
        # never on Jetson, where it crashes torch's NVML fabric query.
        from openral_sim._sidecar_common import default_expandable_segments  # noqa: PLC0415

        default_expandable_segments()
        try:
            from lerobot.rewards.topreward.configuration_topreward import (  # noqa: PLC0415
                TOPRewardConfig,
            )
            from lerobot.rewards.topreward.modeling_topreward import (  # noqa: PLC0415
                TOPRewardModel,
            )
            from lerobot.rewards.topreward.processor_topreward import (  # noqa: PLC0415
                TOPRewardEncoderProcessorStep,
            )
        except ImportError as exc:  # pragma: no cover — env-dependent
            raise ROSConfigError(
                "TOPReward monitor needs lerobot 0.6.0 + transformers; install with "
                "`just sync --all-packages --group vla` (a default group; a 4-bit "
                f"load also needs OpenRAL Pro, ADR-0123). Underlying: {exc}"
            ) from exc

        # success_threshold stays -inf (TOPRewardConfig default) so compute_reward
        # returns the raw log-prob; score() normalizes the prefix sweep.
        # lerobot loads ``vlm_name`` with no revision, so ``repo@sha`` is resolved to
        # its local snapshot first and handed over as a path.
        from openral_rskill import (  # noqa: PLC0415
            require_vlm_processor_files,
            split_repo_revision,
        )

        vlm_name = _snapshot_dir(*split_repo_revision(self._weights_source))
        require_vlm_processor_files(vlm_name, what=f"rSkill {self._model_id!r}")
        cfg = TOPRewardConfig(vlm_name=vlm_name, device=self._device, fps=self._fps)
        model = TOPRewardModel(cfg).eval()
        # Constructed directly (not ``from_pretrained``), lerobot leaves the VLM where
        # ``from_pretrained`` put it: a bitsandbytes pack is already on the GPU, a bf16
        # checkpoint on the CPU. Move the latter, or it would score on the CPU.
        if not getattr(model.model, "is_quantized", False):
            model.to(self._device)
        encoder = TOPRewardEncoderProcessorStep(
            vlm_name=cfg.vlm_name,
            image_key=cfg.image_key,
            task_key=cfg.task_key,
            default_task=cfg.default_task,
            max_frames=self._max_frames,
            fps=cfg.fps,
            prompt_prefix=cfg.prompt_prefix,
            prompt_suffix_template=cfg.prompt_suffix_template,
            add_chat_template=cfg.add_chat_template,
            max_length=cfg.max_input_length,
        )
        # The loaded video processor's temporal patch: the shortest clip it takes.
        video_processor = getattr(encoder._processor, "video_processor", None)
        self._min_clip_frames = int(getattr(video_processor, "temporal_patch_size", 1))
        # Assigned only once both are ready: a failed load (an OOM on the device move)
        # leaves the monitor unloaded, so a later warm_up() retries instead of
        # returning early with no encoder.
        self._model, self._encoder = model, encoder

    def _score_clip(self, video: Tensor, task: str) -> float:
        """One raw ``log P("True")`` for a clip tensor ``(1, T, H, W, 3)`` uint8."""
        import torch  # noqa: PLC0415
        from lerobot.lerobot_types import TransitionKey  # noqa: PLC0415

        # The Qwen video processor pads a clip to a whole temporal patch by repeating
        # its last frame, but transformers 5.22 refuses one shorter than a patch
        # before it gets there. Pad a short prefix the same way first.
        short = self._min_clip_frames - int(video.shape[1])
        if short > 0:
            video = torch.cat((video, video[:, -1:].expand(-1, short, -1, -1, -1)), dim=1)
        transition = {
            TransitionKey.OBSERVATION: {self._encoder.image_key: video},
            TransitionKey.COMPLEMENTARY_DATA: {"task": task},
        }
        obs = self._encoder(transition)[TransitionKey.OBSERVATION]
        batch = {
            k: (v.to(self._device) if isinstance(v, torch.Tensor) else v) for k, v in obs.items()
        }
        with torch.no_grad():
            return float(self._model.compute_reward(batch).item())

    def score(self, frames: list[Frame], task: str) -> tuple[list[float], list[float]]:
        """Score a clip → ``(progress, success)`` per-frame lists in ``[0, 1]``.

        Prefix-sweep: score ``frames[:L]`` at ``num_samples`` anchor lengths,
        min-max normalize raw log-probs within the queried window, then
        interpolate to one value per frame. ``success`` mirrors ``progress`` —
        TOPReward has a single head, so normalized progress IS the signal.
        """
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        if not frames:
            raise ROSConfigError("reward score requires at least one frame")
        if not task.strip():
            raise ROSConfigError("reward score requires a non-empty task instruction")
        w, h = frames[0].width, frames[0].height
        if any(f.width != w or f.height != h for f in frames):
            raise ROSConfigError("all frames in a clip must share width/height")

        self._ensure_ready()
        # BGR888 bytes -> RGB uint8 (T, H, W, 3)
        video = torch.stack(
            [
                torch.from_numpy(
                    np.ascontiguousarray(
                        np.frombuffer(f.bgr, dtype=np.uint8).reshape(h, w, 3)[:, :, ::-1]
                    )
                )
                for f in frames
            ]
        )
        n = len(frames)
        anchors = np.unique(np.linspace(1, n, min(self._num_samples, n)).round().astype(np.int64))
        vals = np.asarray(
            [self._score_clip(video[: int(L)].unsqueeze(0), task.strip()) for L in anchors],
            dtype=np.float64,
        )
        if vals.size == 1 or float(vals.max()) == float(vals.min()):
            vals = np.ones_like(vals, dtype=np.float64)
        else:
            vals = (vals - vals.min()) / (vals.max() - vals.min())
        if len(anchors) == n:
            progress = vals
        else:
            progress = np.interp(
                np.arange(1, n + 1, dtype=np.float64), anchors.astype(np.float64), vals
            )
        series = [float(x) for x in progress]
        return series, list(series)

    def assess(self, frames: list[Frame], task: str) -> dict[str, Any]:
        """Score ``frames`` and summarize the window for the Reasoner.

        Same keys as
        ``RobometerInProcessReward.assess``.
        """
        from openral_runner.backends.reward.frame_source import assess_from_score  # noqa: PLC0415

        progress, success = self.score(frames, task)
        return assess_from_score(
            progress, success, success_threshold=self._success_threshold, frames_seen=len(frames)
        )

    def close(self) -> None:
        """Release the in-process model + free CUDA memory."""
        self._encoder = None
        if self._model is not None:
            self._model = None
            try:
                import torch  # noqa: PLC0415

                torch.cuda.empty_cache()
            except Exception as exc:  # pragma: no cover — torch optional / no CUDA
                # torch's CUDA teardown has no documented exception contract
                # (RuntimeError, or AttributeError mid interpreter shutdown).
                log.debug("topreward_reward.close_failed", error=repr(exc))


def build_topreward_monitor(manifest: RSkillManifest, *, device: str = "cuda") -> TOPRewardMonitor:
    """Build a ``TOPRewardMonitor`` from a ``reward.backend == "topreward"`` manifest.

    Raises:
        ROSConfigError: If the manifest is not a reward manifest, or a commercial
            deployment may not load the weights' license.
    """
    if manifest.kind != "reward" or manifest.reward is None:
        raise ROSConfigError(
            f"build_topreward_monitor requires a reward manifest, got {manifest.name!r}"
        )
    check_deployment_license(manifest)
    # ADR-0123/0139: bf16 upstream open, the int4 variant's NF4 pack under Pro.
    dtype = runtime_dtype_for_manifest(manifest)
    return TOPRewardMonitor(
        model_id=manifest.name,
        weights_source=manifest_weights_source(manifest, dtype),  # load() resolves an @sha pin
        success_threshold=manifest.reward.success_threshold,
        fps=manifest.reward.target_fps,
        device=device,
    )
