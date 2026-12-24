# SPDX-License-Identifier: Apache-2.0

"""Bailing-specific AWEX metadata compatibility; no runtime monkeypatches."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def normalize_bailing_awex_config(config: Any) -> Any:
    """Expose nested language metadata on a private Bailing VL config copy."""
    text_config = getattr(config, "text_config", None)
    if text_config is None or not (
        getattr(config, "model_type", "") == "bailing_moe_v3_vl"
        or type(config).__name__ == "BailingMoeV3VLConfig"
    ):
        return config

    config = deepcopy(config)
    for field in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "attention_dropout",
        "max_position_embeddings",
        "rope_theta",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "tie_word_embeddings",
    ):
        if not hasattr(config, field) and hasattr(config.text_config, field):
            setattr(config, field, getattr(config.text_config, field))
    return config
