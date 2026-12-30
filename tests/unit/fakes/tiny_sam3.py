"""Tiny real SAM 3 checkpoints: transformers' own classes, random weights, about 1 MB.

What a loopback Hub (``fake_hub``) serves in place of the gated 3 GB ``facebook/sam3``, so
a test runs the real ``from_pretrained`` and reads its real load report.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

_VISION: dict[str, Any] = {
    "backbone_config": {
        "model_type": "sam3_vit_model",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "image_size": 56,
        "pretrain_image_size": 56,
        "window_size": 2,
        "global_attn_indexes": [0],
    },
    "fpn_hidden_size": 32,
    "backbone_feature_sizes": [[16, 16], [8, 8], [4, 4]],
}
_LAYER: dict[str, Any] = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_layers": 1,
    "num_attention_heads": 2,
}


def tiny_sam3_files(*, drop: str) -> dict[str, bytes]:
    """The files of a tiny ``Sam3Model`` checkpoint without the weights named ``drop*``."""
    from transformers import Sam3Config, Sam3Model

    model = Sam3Model(
        Sam3Config(
            vision_config=_VISION,
            text_config={
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "projection_dim": 32,
                "eos_token_id": 1,
            },
            geometry_encoder_config=_LAYER,
            detr_encoder_config=_LAYER,
            detr_decoder_config={**_LAYER, "num_queries": 4},
            mask_decoder_config={"hidden_size": 32, "num_attention_heads": 2},
        )
    )
    kept = {k: v for k, v in model.state_dict().items() if not k.startswith(drop)}
    with tempfile.TemporaryDirectory() as folder:
        model.save_pretrained(folder, state_dict=kept)
        return {path.name: path.read_bytes() for path in Path(folder).iterdir()}


def tiny_sam3_tracker() -> Any:
    """A tiny ``Sam3TrackerModel``."""
    from transformers import Sam3TrackerConfig, Sam3TrackerModel

    return Sam3TrackerModel(
        Sam3TrackerConfig(
            vision_config=_VISION,
            prompt_encoder_config={"hidden_size": 32, "image_size": 56, "mask_input_channels": 8},
            mask_decoder_config={
                "hidden_size": 32,
                "mlp_dim": 64,
                "num_attention_heads": 2,
                "iou_head_hidden_dim": 32,
            },
        )
    )
