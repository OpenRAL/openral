"""LocateAnything-3B inference server — runs INSIDE the isolated sidecar venv.

Exec'd by ``tools.locateanything_sidecar`` inside a ``transformers==4.57.1``
virtualenv (see that file for why it can't share the runtime's
``transformers>=5`` env). Loads the model once (bf16, or NF4 with OpenRAL Pro's config) and
answers detection requests over ZMQ REP + msgpack.

Deliberately thin: returns the model's raw generated text. ``<ref>``/``<box>``
parsing, degenerate-box filtering, and ``ObjectsMetadata`` construction live
in the main-env backend
(``openral_runner.backends.gstreamer.locateanything_detector``), unit-testable
without a GPU or this venv.

Wire protocol (msgpack dict in, msgpack dict out, ZMQ REQ/REP):

    {"op": "ping"}                              -> {"ok": True, "model": <id>,
                                                    "quantization": "none"|"nf4"}
    {"op": "detect", "image": <png/jpeg bytes>,
     "query": "person", "max_side": 1024,
     "mode": "hybrid", "max_new_tokens": 1024,
     "instance": <id>}                          -> {"ok": True, "answer": <str>,
                                                    "norm": 1000}
    {"op": "shutdown", "instance": <id>}        -> {"ok": True}

Every reply also carries ``"identity"``: what the sidecar loaded, as in the ping.
Its ``"instance"`` is the id of this one process: a client reads it from the ping's reply
and sends it with every other request, else the reply is an error.
On any exception the reply is ``{"ok": False, "error": <str>}``.

This is real upstream model code (no mocks, CLAUDE.md §1.11). ``trust_remote_code``
is True because the model ships custom modeling files; the operator opts into
that risk by launching the sidecar for this specific model.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import secrets
import sys
import time

import msgpack
import torch
import zmq
from PIL import Image
from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer, BitsAndBytesConfig


def _split_model_ref(model_ref: str) -> tuple[str, str]:
    """Split the required ``repo@revision`` custom-code reference."""
    repo_id, _, revision = model_ref.partition("@")
    # A branch or tag can move to new checkpoint code; only a full commit sha is
    # immutable. Same rule as openral_sim.policies._policy_loading.is_commit_sha,
    # which this sidecar venv cannot import.
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError(
            "LocateAnything executes checkpoint-supplied code; "
            "--model must be an immutable 'repo@<40-hex commit sha>' reference, "
            f"got {model_ref!r}."
        )
    return repo_id, revision


def _pro_bnb_kwargs(config_json: str | None) -> dict[str, object]:
    """The ``BitsAndBytesConfig`` kwargs OpenRAL Pro chose, as the launcher passed them.

    This venv has no OpenRAL Pro; ``tools/locateanything_sidecar.py`` asks Pro for the config and
    hands it over as ``--quantization-config`` (ADR-0123).
    """
    if not config_json:
        raise SystemExit(
            "NF4 needs OpenRAL Pro (ADR-0123): start this sidecar through "
            "tools/locateanything_sidecar.py with OpenRAL Pro installed, which passes --quantization-config."
        )
    return dict(json.loads(config_json))


def _load(model_ref: str, quantization_config: str | None) -> tuple[object, object, object]:
    """Load tokenizer, processor, and the model on the GPU.

    Without ``quantization_config`` (the open default) the upstream checkpoint
    loads at bf16; a pre-quantized checkpoint is refused. With it (OpenRAL Pro)
    the load is NF4: the rSkill's int4 variant pack ships prequantized bnb-NF4,
    whose config.json ``quantization_config`` makes ``from_pretrained`` load
    packed weights directly. A fresh ``BitsAndBytesConfig`` there would
    re-quantize over already-packed weights ("Error(s) in loading state_dict for
    Linear"), so only supply one when the source isn't self-describing (e.g.
    upstream bf16).
    """
    model_id, revision = _split_model_ref(model_ref)
    config = AutoConfig.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=True,
    )
    prequantized = getattr(config, "quantization_config", None) is not None
    # Both NF4 paths need Pro's config (a packed checkpoint keeps its own embedded
    # quantization settings); without one only an unquantized checkpoint loads, at bf16.
    bf16 = quantization_config is None and not prequantized
    pro_kwargs = {} if bf16 else _pro_bnb_kwargs(quantization_config)
    load_kwargs: dict[str, object] = {
        "dtype": torch.bfloat16,
        "revision": revision,
        "trust_remote_code": True,
        "device_map": {"": 0},
    }
    if not prequantized and not bf16:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(**pro_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=True,
    )
    model = AutoModel.from_pretrained(model_id, **load_kwargs).eval()
    return tokenizer, processor, model


@torch.no_grad()
def _detect(
    tokenizer: object,
    processor: object,
    model: object,
    *,
    image: Image.Image,
    query: str,
    max_side: int,
    mode: str,
    max_new_tokens: int,
) -> str:
    """Run one open-vocabulary detection and return the raw generated text."""
    w, h = image.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / longest
        image = image.resize((round(w * scale), round(h * scale)), Image.LANCZOS)

    prompt = f"Locate all the instances that matches the following description: {query}."
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }
    ]
    text = processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = processor.process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos, return_tensors="pt").to("cuda")

    response = model.generate(
        pixel_values=inputs["pixel_values"].to(torch.bfloat16),
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        image_grid_hws=inputs.get("image_grid_hws", None),
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        generation_mode=mode,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        verbose=False,
    )
    return response[0] if isinstance(response, tuple) else response


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="nvidia/LocateAnything-3B")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5757)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument(
        "--quantization-config",
        default=None,
        help="BitsAndBytesConfig kwargs as JSON, from OpenRAL Pro via tools/locateanything_sidecar.py (ADR-0123).",
    )
    ap.add_argument("--mode", default="hybrid", choices=["fast", "slow", "hybrid"])
    args = ap.parse_args()

    print(
        f"[la-server] loading {args.model} ({'NF4' if args.quantization_config else 'bf16'})...",
        flush=True,
    )
    t0 = time.perf_counter()
    tokenizer, processor, model = _load(args.model, args.quantization_config)
    print(
        f"[la-server] loaded in {time.perf_counter() - t0:.1f}s; "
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

    print(f"[la-server] listening on tcp://{args.host}:{args.port}", flush=True)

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
            elif op == "detect":
                image = Image.open(io.BytesIO(req["image"])).convert("RGB")
                answer = _detect(
                    tokenizer,
                    processor,
                    model,
                    image=image,
                    query=req["query"],
                    max_side=int(req.get("max_side", args.max_side)),
                    mode=req.get("mode", args.mode),
                    max_new_tokens=int(req.get("max_new_tokens", args.max_new_tokens)),
                )
                send({"ok": True, "answer": answer, "norm": 1000})
            else:
                send({"ok": False, "error": f"unknown op {op!r}"})
        except Exception as exc:
            send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    print("[la-server] shutting down", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
