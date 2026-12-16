from dataclasses import dataclass
from typing import List, Optional

from ..llama.config import ModelConfig as LlamaConfig


@dataclass
class ModelConfig(LlamaConfig):
    num_loops: int = 1
    loop_loss_weights: Optional[List[float]] = None
    skip_loop_final_norm: bool = False
    tie_word_embeddings: bool = False
    hidden_act: str = "silu"

    def __post_init__(self):
        super().__post_init__()
        # The reference gives the auxiliary loop losses precedence over num_loops.
        if self.loop_loss_weights:
            self.num_loops = len(self.loop_loss_weights) + 1
        if type(self.num_loops) is not int or self.num_loops < 1:
            raise ValueError("Nanbeige num_loops must be a positive integer")
        if self.num_hidden_layers < 1:
            raise ValueError("Nanbeige requires at least one physical layer")
        if self.hidden_act != "silu" or self.mlp_bias:
            raise ValueError("Nanbeige requires a bias-free SwiGLU MLP")
        if self.rope_traditional:
            raise ValueError("Nanbeige requires rotate-half RoPE")
        if len(self.layer_types) != self.num_hidden_layers or any(
            kind != "full_attention" for kind in self.layer_types
        ):
            raise ValueError("Nanbeige requires full attention in every layer")
