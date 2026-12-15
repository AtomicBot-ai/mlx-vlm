# Copyright © 2026 Neywa Labs Inc.

from dataclasses import dataclass

from ..base import BaseModelConfig


@dataclass
class ModelConfig(BaseModelConfig):
    model_type: str = "mistral_contrastive"
    eos_token_id: int = 2
    projection_dim: int = 1024
    logit_scale_init: float = 2.659260036932778
    text_vocab_size: int = 131072
    text_dim: int = 1792
    text_head_dim: int = 128
    text_intermediate_size: int = 4864
    text_num_attention_heads: int = 14
    text_num_hidden_layers: int = 14
    text_norm_eps: float = 1e-5
    text_rope_theta: float = 1000000.0
    vision_dim: int = 1024
    vision_head_dim: int = 128
    vision_intermediate_size: int = 4096
    vision_num_attention_heads: int = 8
    vision_num_hidden_layers: int = 24
    vision_norm_eps: float = 1e-5
    vision_rope_theta: float = 10000.0
    num_channels: int = 3
    patch_size: int = 14
    spatial_merge_size: int = 2
    ln_pre: bool = True
    temporal_mlp_ratio: float = 4
    temporal_num_attention_heads: int = 8
    temporal_num_hidden_layers: int = 4
    temporal_rope_theta: float = 10000.0
