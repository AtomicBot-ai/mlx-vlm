from dataclasses import dataclass, field
from typing import Optional

from ..base import BaseModelConfig
from ..modernbert.config import ModelConfig as ModernBertConfig
from ..phi4mm.config import VisionConfig as SiglipConfig


@dataclass
class TextConfig(ModernBertConfig):
    model_type: str = "modernbert"
    vocab_size: int = 262152
    hidden_size: int = 768
    num_hidden_layers: int = 22
    intermediate_size: int = 1152
    num_attention_heads: int = 12
    norm_eps: float = 1e-12
    global_rope_theta: float = 150000.0
    local_rope_theta: float = 160000.0
    rope_parameters: Optional[dict] = None

    def __post_init__(self):
        if self.rope_parameters:
            self.global_rope_theta = self.rope_parameters["full_attention"][
                "rope_theta"
            ]
            self.local_rope_theta = self.rope_parameters["sliding_attention"][
                "rope_theta"
            ]


@dataclass
class VisionConfig(SiglipConfig):
    patch_size: int = 16
    num_patches: int = 4096
    hidden_act: str = "gelu_pytorch_tanh"
    rope_scale: float = 0.0

    def __post_init__(self):
        side = int(self.num_patches**0.5)
        if side * side != self.num_patches:
            raise ValueError("num_patches must be a square positional embedding grid")
        if self.rope_scale:
            raise ValueError("Nonzero vision rope_scale is not supported")
        self.image_size = side * self.patch_size


@dataclass
class ModelConfig(BaseModelConfig):
    model_type: str = "modernvbertr2_granite_naflex_qformer"
    text_config: TextConfig = field(default_factory=TextConfig)
    vision_config: VisionConfig = field(default_factory=VisionConfig)
    qformer_config: dict = field(
        default_factory=lambda: {
            "hidden_size": 1152,
            "num_attention_heads": 18,
            "intermediate_size": 3072,
            "encoder_hidden_size": 1152,
            "num_hidden_layers": 1,
            "layer_norm_eps": 1e-12,
        }
    )
    additional_vocab_size: int = 40
    image_token_id: int = 262191
    embedding_dim: int = 128
    downsample_rate: str = "2/4"
    qformer_spatial_offset: Optional[int] = None
    use_projector_pos_embed: bool = True
    projector_pos_embed_grid_size: int = 32
    use_image_newline: bool = True
    model_path: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            self.text_config = TextConfig.from_dict(self.text_config)
        if isinstance(self.vision_config, dict):
            self.vision_config = VisionConfig.from_dict(self.vision_config)
