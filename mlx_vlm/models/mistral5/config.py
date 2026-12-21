from dataclasses import dataclass
from typing import Optional

from ..base import BaseModelConfig
from ..pixtral import VisionConfig


def expert_partitions(moe):
    # Flash's reference sums four BF16 partial results for each routed FFN.
    return 4 if moe["expert_hidden_dim"] == 7168 else 1


@dataclass
class TextConfig(BaseModelConfig):
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    head_dim: int
    hybrid_layer_pattern: str
    gdp: dict
    dsa: dict
    moe: dict
    num_residuals: int
    max_forget: float
    rms_norm_eps: float = 1e-5
    squared_relu_tanh_clamp_scale: float = 16.0
    max_position_embeddings: int = 1048576
    model_type: str = "mistral5"
    num_key_value_heads: int = 1
    mtp: Optional[dict] = None

    def __post_init__(self):
        if (
            self.num_key_value_heads != 1
            or self.gdp["n_v_heads"] != self.gdp["n_qk_heads"]
        ):
            raise ValueError("Mistral 5 requires MQA and matching GDP head counts")
        if self.moe["router_bias_space"] not in ("logit", "score"):
            raise ValueError("Unknown Mistral 5 router bias space")

    @property
    def blocks(self):
        # The checkpoint numbers individual mixer and FFN slots. Each mixer
        # owns one cache entry, even when the next slot is another mixer.
        pattern = self.hybrid_layer_pattern
        i = 0
        while i < len(pattern):
            if pattern[i] not in "M*":
                raise ValueError(f"Expected a mixer at position {i} in {pattern!r}")
            has_ffn = i + 1 < len(pattern) and pattern[i + 1] in "-E"
            yield i, pattern[i], pattern[i + 1] if has_ffn else None
            i += 1 + has_ffn

    @property
    def num_hidden_layers(self):
        return sum(1 for _ in self.blocks)


@dataclass
class ModelConfig(BaseModelConfig):
    text_config: TextConfig
    vision_config: VisionConfig
    model_type: str = "mistral5"
    image_token_id: int = 10
    spatial_merge_size: int = 2
    eos_token_id: int = 2
    thinking_start_token: str = "[THINK]"
    thinking_end_token: str = "[/THINK]"

    @property
    def image_token_index(self):
        return self.image_token_id

    @classmethod
    def from_dict(cls, params):
        config = super().from_dict(params)
        if isinstance(config.text_config, dict):
            config.text_config = TextConfig.from_dict(config.text_config)
        if isinstance(config.vision_config, dict):
            config.vision_config = VisionConfig.from_dict(config.vision_config)
        return config


def from_consolidated(params):
    """Adapt native Mistral 5 params.json without modifying the snapshot."""
    wide = params["residual"]["wide_residual"]
    vision = params["vision_encoder"]
    if params["n_layers"] != len(params["hybrid_layer_pattern"]):
        raise ValueError("Mistral 5 layer count does not match hybrid_layer_pattern")
    text = TextConfig(
        hidden_size=params["dim"],
        intermediate_size=params["hidden_dim"],
        vocab_size=params["vocab_size"],
        num_attention_heads=params["n_heads"],
        num_key_value_heads=params["n_kv_heads"],
        head_dim=params["head_dim"],
        hybrid_layer_pattern=params["hybrid_layer_pattern"],
        gdp=params["gdp"],
        dsa=params["dsa"],
        moe=params["moe"],
        num_residuals=wide["num_residuals"],
        max_forget=wide["retention"]["max_forget"],
        rms_norm_eps=params["norm_eps"],
        squared_relu_tanh_clamp_scale=params["squared_relu_tanh_clamp_scale"],
        max_position_embeddings=params["max_position_embeddings"],
        mtp=params.get("mtp"),
    )
    return dict(
        model_type="mistral5",
        text_config=text.to_dict(),
        vision_config=dict(
            vision,
            model_type="pixtral",
            head_dim=vision["hidden_size"] // vision["num_attention_heads"],
        ),
        spatial_merge_size=vision["spatial_merge_size"],
        image_token_id=vision["image_token_id"],
        eos_token_id=2,
    )
