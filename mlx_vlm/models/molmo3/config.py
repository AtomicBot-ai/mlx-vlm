from dataclasses import dataclass, field

from ..base import BaseModelConfig


@dataclass
class VisionConfig(BaseModelConfig):
    model_type: str = "molmo3_vision"
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 25
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int = 72
    layer_norm_eps: float = 1e-6
    image_size: tuple = (378, 378)
    patch_size: int = 14
    num_channels: int = 3
    hidden_act: str = "gelu_pytorch_tanh"
    attention_bias: bool = True
    num_position_embeddings: int = None

    def __post_init__(self):
        size = (
            (self.image_size, self.image_size)
            if isinstance(self.image_size, int)
            else self.image_size
        )
        if size[0] != size[1] or self.num_channels != 3:
            raise ValueError("Molmo3 expects square RGB vision inputs")
        if (
            self.num_key_value_heads != self.num_attention_heads
            or not self.attention_bias
        ):
            raise ValueError(
                "Molmo3 vision attention requires equal query/key heads and biases"
            )
        if self.num_position_embeddings not in (None, self.grid_size**2):
            raise ValueError("Vision position embeddings must match the patch grid")
        if self.hidden_act not in ("gelu_pytorch_tanh", "gelu"):
            raise ValueError("Unsupported Molmo3 vision activation")

    @property
    def grid_size(self):
        size = (
            self.image_size if isinstance(self.image_size, int) else self.image_size[0]
        )
        return size // self.patch_size


@dataclass
class TextConfig(BaseModelConfig):
    model_type: str = "molmo3_text"
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 152064
    additional_vocab_size: int = 128
    rope_parameters: dict = field(
        default_factory=lambda: {"rope_theta": 5000000.0, "rope_type": "default"}
    )
    eos_token_id: int = 151645
    pad_token_id: int = 151643
    max_position_embeddings: int = 16384
    hidden_act: str = "silu"
    qk_norm_type: str = "qwen3"
    attention_bias: bool = False

    def __post_init__(self):
        if (
            self.hidden_act != "silu"
            or self.qk_norm_type != "qwen3"
            or self.attention_bias
        ):
            raise ValueError(
                "Molmo3 text requires SiLU, Qwen3 QK norms, and bias-free attention"
            )
        if self.additional_vocab_size != 128:
            raise ValueError("Molmo3 requires 128 additional token embeddings")
        if self.rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("Molmo3 only supports default RoPE")

    @property
    def rope_theta(self):
        return self.rope_parameters["rope_theta"]


@dataclass
class AdapterConfig(BaseModelConfig):
    vision_feature_layer: tuple = (24, 18)
    hidden_size: int = 1152
    intermediate_size: int = 9728
    num_attention_heads: int = 16
    head_dim: int = 72
    num_pooling_positions: int = 9
    text_hidden_size: int = 2560
    hidden_act: str = "silu"
    attention_bias: bool = True
    mlp_bias: bool = False

    def __post_init__(self):
        if self.hidden_size != self.num_attention_heads * self.head_dim:
            raise ValueError("Adapter width must match its attention heads")
        if self.hidden_act != "silu" or not self.attention_bias or self.mlp_bias:
            raise ValueError(
                "Unsupported Molmo3 adapter activation or bias configuration"
            )


@dataclass
class ModelConfig(BaseModelConfig):
    model_type: str = "molmo3"
    text_config: TextConfig = field(default_factory=TextConfig)
    vision_config: VisionConfig = field(default_factory=VisionConfig)
    adapter_config: AdapterConfig = field(default_factory=AdapterConfig)
    image_start_token_id: int = 151936
    image_end_token_id: int = 151937
    image_patch_id: int = 151938
    image_col_id: int = 151939
    low_res_image_start_token_id: int = 151940
    image_low_res_id: int = 151942
    frame_start_token_id: int = 151943
    frame_end_token_id: int = 151944
    point_patch_id: int = 151950
    point_subpatch_id: int = 151951
    point_loc_id: int = 151952
    seg_mask_id: int = 151953
    center_patch_id: int = 151954
    corresponding_patch_id: int = 151955
    point_query_dims: tuple = (512, 512, 32)
    pointer_rope_theta: float = 50000.0
    subpatch_hidden_size: int = 512
    subpatch_location_size: int = 4
    subpatch_conv_kernel: int = 3
    patch_position_embedding_size: int = 512
    mask_diffusion_steps: int = 2
    presence_threshold: float = 0.5
    eos_token_id: int = 151645

    def __post_init__(self):
        for name, cls in (
            ("text_config", TextConfig),
            ("vision_config", VisionConfig),
            ("adapter_config", AdapterConfig),
        ):
            value = getattr(self, name)
            if isinstance(value, dict):
                setattr(self, name, cls.from_dict(value))
        if (
            max(self.adapter_config.vision_feature_layer)
            >= self.vision_config.num_hidden_layers
        ):
            raise ValueError("vision_feature_layer is outside the vision encoder")

    @property
    def vision_token_ids(self):
        return [
            self.image_patch_id,
            self.image_low_res_id,
            self.image_col_id,
            self.image_start_token_id,
            self.low_res_image_start_token_id,
            self.image_end_token_id,
            self.frame_start_token_id,
            self.frame_end_token_id,
        ]

    @property
    def grounding_token_ids(self):
        return [
            self.point_patch_id,
            self.point_subpatch_id,
            self.point_loc_id,
            self.seg_mask_id,
            self.center_patch_id,
        ]

    @property
    def num_hidden_layers(self):
        return self.text_config.num_hidden_layers

    @property
    def hidden_size(self):
        return self.text_config.hidden_size

    @property
    def vocab_size(self):
        return self.text_config.vocab_size
