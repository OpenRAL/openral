"""Qwen3.5-4B scene-VLM inference server — runs INSIDE the isolated sidecar venv.

Exec'd by ``tools.qwen_vlm_sidecar`` (see that file for why out-of-process).
Loads the model once (bf16, or NF4 with OpenRAL Pro's config) and answers scene questions
over ZMQ REP + msgpack. Deliberately thin: returns the model's answer text
verbatim; the main-env backend
(``openral_runner.backends.gstreamer.qwen_scene_vlm``) only strips
whitespace, keeping the protocol unit-testable without a GPU.

Wire protocol (msgpack dict in/out, ZMQ REQ/REP):

    {"op": "ping"}                                  -> {"ok": True, "model": <id>,
                                                        "quantization": "none"|"nf4"}
    {"op": "query", "image": <png/jpeg bytes>,
     "question": "Has the robot grasped the mug?",
     "max_side": 1024, "max_new_tokens": 256,
     "instance": <id>}                              -> {"ok": True, "answer": <str>}
    {"op": "shutdown", "instance": <id>}            -> {"ok": True}

Every reply also carries ``"identity"``: what the sidecar loaded, as in the ping.
Its ``"instance"`` is the id of this one process: a client reads it from the ping's reply
and sends it with every other request, else the reply is an error.
On any exception: ``{"ok": False, "error": <str>}``.

Real upstream model code, no mocks (§1.11); validated by the GPU-gated
``tests/sim/test_qwen_scene_vlm_e2e.py``, not asserted blind here (§1.2).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import os
import secrets
import sys
import time

# Reduce CUDA allocator fragmentation for the NF4 load on tight (8 GB) GPUs —
# transformers 5.x's parallel tensor loader spikes VRAM before bitsandbytes
# quantizes. Must be set before torch initializes its CUDA allocator, so the
# version is read from installed metadata rather than `import torch`. torch
# renamed this var in 2.9 (PYTORCH_CUDA_ALLOC_CONF -> PYTORCH_ALLOC_CONF) and
# warns on the old spelling. `make_isolated_env` (the boot helper) usually
# sets this already; duplicated here so running this file directly is still
# correct — this module has no `openral_*` on the path to share the logic.
# Same Jetson gate as openral_sim._sidecar_common.default_expandable_segments,
# which this sidecar venv cannot import: never on L4T (NVML fabric-query crash).
if not os.path.exists("/etc/nv_tegra_release"):
    _torch_mm = tuple(map(int, importlib.metadata.version("torch").split(".")[:2]))
    _alloc_var = "PYTORCH_ALLOC_CONF" if _torch_mm >= (2, 9) else "PYTORCH_CUDA_ALLOC_CONF"
    os.environ.setdefault(_alloc_var, "expandable_segments:True")

import msgpack
import torch
import zmq
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)


def _pro_bnb_kwargs(config_json: str | None) -> dict[str, object]:
    """The ``BitsAndBytesConfig`` kwargs OpenRAL Pro chose, as the launcher passed them.

    This venv has no OpenRAL Pro; ``tools/qwen_vlm_sidecar.py`` asks Pro for the config and
    hands it over as ``--quantization-config`` (ADR-0123).
    """
    if not config_json:
        raise SystemExit(
            "NF4 needs OpenRAL Pro (ADR-0123): start this sidecar through "
            "tools/qwen_vlm_sidecar.py with OpenRAL Pro installed, which passes --quantization-config."
        )
    return dict(json.loads(config_json))


def _load(model_id: str, quantization_config: str | None) -> tuple[object, object]:
    """Load the processor and the model on the GPU.

    ``Qwen/Qwen3.5-4B`` registers as ``Qwen3_5ForConditionalGeneration``
    (model_type ``qwen3_5``) — ``AutoModelForImageTextToText`` in
    transformers 5.x.

    Without ``quantization_config`` (the open default) the full-precision
    checkpoint loads at bf16 (~9 GB); a pre-quantized checkpoint is refused.
    With it (OpenRAL Pro), two NF4 paths, auto-selected by whether ``model_id``
    is already quantized: the rSkill's int4 variant pack loads 4-bit weights
    directly (~3.3 GB), no bf16 spike; raw upstream (e.g. ``Qwen/Qwen3.5-4B``)
    quantizes NF4 at load, forcing serial materialization since transformers
    5.x's concurrent bf16 loader OOMs a tight 8 GB card.
    """
    # ``org/repo@rev`` pins every artifact to one commit (the manifest's weights_uri pin);
    # a local directory or a bare repo id loads as is.
    revision = None
    if "@" in model_id and not os.path.isdir(model_id):
        model_id, revision = model_id.rsplit("@", 1)
    cfg = AutoConfig.from_pretrained(model_id, revision=revision)
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)

    prequantized = getattr(cfg, "quantization_config", None) is not None
    if quantization_config is None and not prequantized:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
            device_map={"": 0},
        ).eval()
        return processor, model

    # Both NF4 paths need Pro's config; a packed checkpoint keeps its own
    # embedded quantization settings.
    bnb_kwargs = _pro_bnb_kwargs(quantization_config)
    if prequantized:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            device_map={"": 0},
        ).eval()
        return processor, model

    import transformers.core_model_loading as _cml

    _cml.GLOBAL_WORKERS = 1
    bnb = BitsAndBytesConfig(**bnb_kwargs)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map={"": 0},
    ).eval()
    return processor, model


@torch.no_grad()
def _query(
    processor: object,
    model: object,
    *,
    image: Image.Image,
    question: str,
    max_side: int,
    max_new_tokens: int,
) -> str:
    """Run one scene query and return the model's generated answer text."""
    w, h = image.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / longest
        image = image.resize((round(w * scale), round(h * scale)), Image.LANCZOS)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }
    ]
    # Thinking left ON deliberately: `enable_thinking=False` is ~3x faster
    # (GB10: ~132 tok/8.4s vs 801 tok/28.9s, same question) but less accurate —
    # non-thinking mode described an occupied gripper as empty, twice. Cost:
    # the trace must finish inside `max_new_tokens` or the </think> strip
    # below no-ops and a truncated scratchpad reads like an answer — hence the
    # 1024 default + the truncation guard below (256/512 both truncated on a
    # question that took ~801 tokens).
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to("cuda")

    generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    # Trim the prompt tokens so only the answer is decoded.
    trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, generated, strict=True)]
    answer = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    # Qwen3.5 is a "thinking" model: it emits a <think>…</think> reasoning trace
    # before the answer. The reasoner wants the conclusion, not the scratchpad, so
    # return only the text after the final </think>.
    if "</think>" in answer:
        answer = answer.rsplit("</think>", 1)[-1]
    # Guard on truncation, not a tag. Hitting the ceiling means the trace
    # never closed, so the strip above no-opped and `answer` is the raw
    # scratchpad — returning that as {"ok": True} lets a reasoner act on
    # garbage (e.g. "The tray is on the right side [603, 126,"). A tag check
    # can't substitute: the opening <think> is in the (trimmed) prompt, so a
    # completion only ever holds the closing tag — `elif "<think>" in answer`
    # is unreachable.
    if len(trimmed[0]) >= max_new_tokens:
        raise RuntimeError(
            f"Qwen hit the {max_new_tokens}-token ceiling, so its <think> trace never "
            "closed and the reply is a truncated reasoning scratchpad, not an answer. "
            "Raise --max-new-tokens."
        )
    return answer.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5759)
    ap.add_argument("--max-side", type=int, default=1024)
    # 1024, not 256: thinking is on (see `_query`), so the budget must cover
    # the <think> trace plus the answer — 256/512 both truncated mid-trace on
    # a question measured at ~801 tokens.
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument(
        "--quantization-config",
        default=None,
        help="BitsAndBytesConfig kwargs as JSON, from OpenRAL Pro via tools/qwen_vlm_sidecar.py (ADR-0123).",
    )
    args = ap.parse_args()

    mode = "NF4" if args.quantization_config else "bf16"
    print(f"[qwen-server] loading {args.model} ({mode})...", flush=True)
    t0 = time.perf_counter()
    processor, model = _load(args.model, args.quantization_config)
    print(
        f"[qwen-server] loaded in {time.perf_counter() - t0:.1f}s; "
        f"VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB",
        flush=True,
    )

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.bind(f"tcp://{args.host}:{args.port}")
    # In every reply: whoever asks may have meant the sidecar that was on this port before.
    # A request names the ``instance`` it is for (``openral_core.sidecar_identity``).
    identity = {
        "model": args.model,
        "quantization": "nf4" if args.quantization_config else "none",
        "instance": os.environ.get("OPENRAL_SIDECAR_INSTANCE") or secrets.token_hex(16),
    }

    def send(reply: dict[str, object]) -> None:
        sock.send(msgpack.packb({**reply, "identity": identity}, use_bin_type=True))

    print(f"[qwen-server] listening on tcp://{args.host}:{args.port}", flush=True)

    while True:
        req = msgpack.unpackb(sock.recv(), raw=False)
        op = req.get("op")
        try:
            if op == "ping":
                send({"ok": True, **identity})
            elif req.get("instance") != identity["instance"]:
                send({"ok": False, "error": "this request is for another sidecar"})
            elif op == "shutdown":
                send({"ok": True})
                break
            elif op == "query":
                image = Image.open(io.BytesIO(req["image"])).convert("RGB")
                answer = _query(
                    processor,
                    model,
                    image=image,
                    question=req["question"],
                    max_side=int(req.get("max_side", args.max_side)),
                    max_new_tokens=int(req.get("max_new_tokens", args.max_new_tokens)),
                )
                send({"ok": True, "answer": answer})
            else:
                send({"ok": False, "error": f"unknown op {op!r}"})
        except Exception as exc:
            send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    print("[qwen-server] shutting down", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
