from dataclasses import dataclass
from typing import Optional

from ..base import BaseModelConfig


@dataclass
class ModelConfig(BaseModelConfig):
    model_type: str = "ergo"
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 2.8284271247461903
    global_attention_every_n_layers: int = 4
    global_attention_scale: Optional[float] = None
    local_attention_window: int = 512
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = False
    quantization: Optional[dict] = None
    quantization_config: Optional[dict] = None


def validate_sharding(config, world_size):
    experts = config.get("num_experts", 256)
    if not isinstance(world_size, int) or not 1 <= world_size <= experts:
        raise ValueError(f"Ergo requires between 1 and {experts} workers")
