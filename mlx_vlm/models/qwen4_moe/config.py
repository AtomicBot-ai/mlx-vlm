from dataclasses import dataclass, field
from typing import ClassVar, Dict, Optional

from ..qwen4.config import ModelConfig as Qwen4ModelConfig
from ..qwen4.config import VisionConfig as Qwen4VisionConfig
from ..qwen4.config import normalize_rope_parameters
from ..qwen4_exp.config import TextConfig as Qwen4ExpTextConfig


@dataclass
class TextConfig(Qwen4ExpTextConfig):
    model_type: str = "qwen4_moe_text"
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    linear_num_value_heads: int = 32
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    num_experts: int = 512
    num_experts_per_tok: int = 10
    shared_expert_intermediate_size: int = 512
    moe_intermediate_size: int = 512
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 32768
    indexer_head_dim: int = 256
    split_ngram_parts: int = 512
    output_gate_type: Optional[str] = None
    rope_parameters: Optional[Dict] = None

    def __post_init__(self):
        self.rope_parameters = normalize_rope_parameters(self.rope_parameters)
        self.output_gate_type = self.output_gate_type or self.hidden_act
        super().__post_init__()


@dataclass
class VisionConfig(Qwen4VisionConfig):
    model_type: str = "qwen4_moe_vision"


@dataclass
class ModelConfig(Qwen4ModelConfig):
    text_config: TextConfig = field(default_factory=TextConfig)
    vision_config: VisionConfig = field(default_factory=VisionConfig)
    model_type: str = "qwen4_moe"

    text_config_class: ClassVar[type] = TextConfig
    vision_config_class: ClassVar[type] = VisionConfig
