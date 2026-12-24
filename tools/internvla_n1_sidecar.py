"""Boot the InternVLA-N1 navigation server in an isolated sidecar venv.

InternNav pins ``transformers==4.51.0`` (+ matching diffusers/accelerate),
incompatible with the openral workspace's transformers 5.x. Runs
out-of-process (like ``rldx``) over ZMQ + msgpack from the ``internvla_n1``
policy adapter (python/sim/src/openral_sim/policies/internvla_n1.py); served
by ``tools/_internvla_n1_server.py``.

InternNav's setup.py drags the full eval stack (habitat/isaac extras), so
this provisions a py3.12 venv with the explicit inference-only pin set from
upstream's ``requirements/internvla_n1.txt`` instead, installs ``internnav``
and ``diffusion_policy`` with ``--no-deps`` (System-1's NavDP needs only
``SinusoidalPosEmb`` from the latter), and skips flash-attn — the server
loads with ``attn_implementation="sdpa"``.

Usage::

    python tools/internvla_n1_sidecar.py \\
        --model InternRobotics/InternVLA-N1-DualVLN \\
        --port 5781 \\
        --quantization nf4

CLAUDE.md compliance:
* Real upstream code in a real subprocess — no mocks (§1.11).
* transformers-pin isolation is the sanctioned sidecar pattern (§3).
* The CC-BY-NC-SA weight-license guard (§1.9) is not here: ``openral rskill install``
  and a commercial deployment enforce it; ``openral sim run`` does not.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import textwrap
from pathlib import Path

from openral_rskill.quantization_gate import sidecar_quantization_args
from openral_sim._sidecar_common import build_parser, run_cmd, run_sidecar, torch_backend

_LABEL = "internvla-n1-sidecar"
_REPO_URL = "https://github.com/InternRobotics/InternNav.git"
# The upstream commit the sidecar runs ("Revise citations in README (#310)",
# 2026-03-10), never the default branch's moving HEAD (``ensure_source``).
_REPO_SHA = "7a5c62400ac45b313d9b709c740b64191556a242"
_DEFAULT_HOME = Path.home() / ".cache" / "openral" / "internvla-n1-sidecar"
# py3.12 matches the workspace; nothing in the inference pin set needs 3.11.
# Validated 2026-10-28 on x86_64 (RTX 5070: same twists and timings as 3.11)
# and aarch64 (Jetson Thor), System-1 included.
_PYTHON = "3.12"

# Inference-only pin set, mirroring upstream requirements/internvla_n1.txt
# (transformers/diffusers/accelerate) minus flash-attn (sdpa instead) and
# depth-camera-filtering (only used by their Go2 ROS scripts).
# torch 2.9.1 on the CUDA index ``torch_backend()`` picks (cu128 on x86_64,
# cu130 on aarch64 for Jetson Thor's sm_110), matching the other sidecars:
# none of transformers 4.51.0 / diffusers 0.32.2 / accelerate 1.4.0 cap torch,
# and PyPI's aarch64 torch wheel is CPU-only, so without --torch-backend the
# 8.3B model would silently run on CPU. See
# ``docs/reference/aarch64-support.md``.
_PINNED_DEPS = [
    "torch==2.9.1",
    "torchvision==0.24.1",
    "transformers==4.51.0",
    # 0.32.2 (NOT the 0.33.1 in requirements/internvla_n1.txt): the DualVLN
    # checkpoint's NextDiT was trained against 0.32.2's LuminaFeedForward, which
    # applies the SwiGLU `2/3` inner-dim reduction (1536→1024). 0.33.1 dropped
    # that, so its FFN builds 1536 and the checkpoint fails to load (size
    # mismatch on traj_dit.*.feed_forward.linear_{1,3}).
    "diffusers==0.32.2",
    "accelerate==1.4.0",
    "numpy<2",
    "pillow",
    "einops",
    "ftfy==6.3.1",
    "pydantic>=2",  # internnav.configs
    "opencv-python-headless",  # DepthAnythingV2 dpt encoder
    "timm",  # DepthAnythingV2 DINOv2 backbone
    "regex",  # LongCLIP tokenizer
    "setuptools<80",  # LongCLIP needs `pkg_resources.packaging` (dropped in setuptools 81+)
    "gym==0.26.2",  # encoder/__init__ eagerly imports resnet_encoders (uses gym.spaces)
    "pyzmq",
    "msgpack",
]
# System-1's NavDP imports exactly one symbol from diffusion_policy
# (SinusoidalPosEmb, torch-only) — install without its heavy dep tree.
_DIFFUSION_POLICY_PIN = (
    "diffusion_policy @ git+https://github.com/real-stanford/diffusion_policy.git"
    "@5ba07ac6661db573af695b419a7947ecb704690f"
)
# Raises nvrtc past the sm_121 ceiling on aarch64 (GB10 / Jetson Thor): torch
# pins nvidia-cuda-nvrtc-cu12==12.8.93 (newest arch sm_120), so any runtime
# nvrtc-jiterator kernel dies with "invalid value for --gpu-architecture" —
# transformers 4.51's Qwen2.5-VL vision stack hits this via `.prod()`, so
# every System-2 replan would fail without it.
_NVRTC_OVERRIDE = (
    Path(__file__).resolve().parent / "sidecar_requirements" / "aarch64-nvrtc-override.txt"
)


def _venv_python(venv: Path) -> str | None:
    """``major.minor`` of the interpreter a venv was created with, from its ``pyvenv.cfg``.

    Example:
        >>> _venv_python(Path("/nonexistent")) is None
        True
    """
    cfg = venv / "pyvenv.cfg"
    if not cfg.is_file():
        return None
    for line in cfg.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() in ("version_info", "version"):
            return ".".join(value.strip().split(".")[:2])
    return None


def _install_deps(*, source: Path, uv: str, quantization: str) -> Path:
    """Provision ``<source>/.venv`` (``_PYTHON``) with the inference pin set."""
    # The shallow clone skips submodules; the encoder package eagerly imports
    # LongCLIP (a submodule), so fetch it. DualVLN's System-1 uses the
    # DepthAnythingV2 encoder, not LongCLIP, but the package __init__ imports
    # both — so the module must be present on disk to load the model at all.
    run_cmd(
        _LABEL,
        ["git", "submodule", "update", "--init", "internnav/model/basemodel/LongCLIP"],
        cwd=source,
    )
    venv = source / ".venv"
    py = venv / "bin" / "python"
    if py.exists() and _venv_python(venv) != _PYTHON:
        # A cached venv from an older pin (py3.11 before 2026-10-28) is rebuilt;
        # installing into it would keep the old interpreter.
        shutil.rmtree(venv)
    if not py.exists():
        run_cmd(_LABEL, [uv, "venv", str(venv), "--python", _PYTHON], cwd=source)
    # Both flags ride on EVERY pass: uv re-resolves the whole env on each
    # `pip install`, so a pass without --overrides sees torch's exact
    # nvidia-cuda-nvrtc-cu12==12.8.93 pin again and downgrades an earlier
    # pass's shim (same failure the LingBot and XR-1 sidecars hit).
    # --torch-backend rides along too: it selects the CUDA wheel over PyPI's
    # aarch64 CPU-only build, which re-resolving without it can swap back in.
    pip = [
        uv,
        "pip",
        "install",
        "--python",
        str(py),
        f"--torch-backend={torch_backend()}",
        "--overrides",
        str(_NVRTC_OVERRIDE),
    ]
    run_cmd(_LABEL, [*pip, *_PINNED_DEPS], cwd=source)
    run_cmd(_LABEL, [*pip, "--no-deps", _DIFFUSION_POLICY_PIN], cwd=source)
    run_cmd(_LABEL, [*pip, "--no-deps", "-e", str(source)], cwd=source)
    if quantization in {"nf4", "int8"}:
        run_cmd(_LABEL, [*pip, "bitsandbytes>=0.45.0"], cwd=source)
    return venv


def _make_wrapper(*, work: Path, source: Path, args: argparse.Namespace) -> Path:
    """Write a tiny argv shim that runs the real server file.

    The server logic lives in ``tools/_internvla_n1_server.py`` (a checked-in
    file, unlike rldx whose wrapper embeds monkey-patches); the shim only
    pins ``sys.argv`` so ``openral_sim._sidecar_common.exec_server``'s
    no-args exec contract holds. (``source`` unused — the server resolves
    ``internnav`` from the venv's editable install.)
    """
    server = Path(__file__).resolve().parent / "_internvla_n1_server.py"
    quant_args = sidecar_quantization_args(args.quantization, what="the InternVLA-N1 sidecar")
    rev_args = ["--revision", args.revision] if args.revision else []
    wrapper = work / "boot_server.py"
    wrapper.write_text(
        textwrap.dedent(
            f'''
            """Boot wrapper produced by tools/internvla_n1_sidecar.py."""
            import runpy
            import sys

            sys.argv = [
                "_internvla_n1_server",
                "--model", {args.model!r},
                "--host", "127.0.0.1",
                "--port", str({args.port}),
                "--quantization", {args.quantization!r},
                *{rev_args!r},
                *{quant_args!r},
            ]
            runpy.run_path({str(server)!r}, run_name="__main__")
            '''
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    return wrapper


def main() -> int:
    parser = build_parser(
        description=__doc__ or "",
        default_home=_DEFAULT_HOME,
        default_embodiment_tag="mobile_base",
        model_help="Checkpoint HF id or local path, e.g. InternRobotics/InternVLA-N1-DualVLN.",
        quant_help="Backbone quantization. NF4 is required to fit the 8.3B "
        "checkpoint on ≤ 8 GiB GPUs; the System-1 NavDP head stays bf16 "
        "(default nf4).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Hub revision (commit sha) of --model, passed to the model and processor loaders.",
    )
    args = parser.parse_args()
    return run_sidecar(
        label=_LABEL,
        family="internvla_n1",
        repo_url=_REPO_URL,
        repo_sha=_REPO_SHA,
        args=args,
        install_deps=_install_deps,
        make_wrapper=_make_wrapper,
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
