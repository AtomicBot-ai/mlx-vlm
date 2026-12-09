from dataclasses import dataclass, field
from typing import Optional

from ..base import BaseModelConfig
from ..smolvlm.config import TextConfig, VisionConfig

NORMALIZATION_MODES = ("IDENTITY", "MEAN_STD", "MIN_MAX", "QUANTILES", "QUANTILE10")


@dataclass
class ModelConfig(BaseModelConfig):
    """SmolVLA policy settings, mirroring LeRobot's ``SmolVLAConfig``.

    ``text_config`` and ``vision_config`` describe the SmolVLM2 backbone.
    ``image_features`` lists the camera names in the order the policy was
    trained with, and ``normalization`` holds the dataset statistics LeRobot
    stores for the cameras, robot state and actions.
    """

    text_config: TextConfig = field(default_factory=TextConfig)
    vision_config: VisionConfig = field(default_factory=VisionConfig)
    model_type: str = "smolvla"
    scale_factor: int = 4
    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    chunk_size: int = 50
    n_action_steps: int = 50
    max_state_dim: int = 32
    max_action_dim: int = 32
    resize_imgs_with_padding: Optional[tuple[int, int]] = (512, 512)
    empty_cameras: int = 0
    adapt_to_pi_aloha: bool = False
    tokenizer_max_length: int = 48
    pad_language_to: str = "longest"
    num_steps: int = 10
    add_image_special_tokens: bool = False
    attention_mode: str = "cross_attn"
    prefix_length: int = -1
    num_expert_layers: int = -1
    num_vlm_layers: int = 16
    self_attn_every_n_layers: int = 2
    expert_width_multiplier: float = 0.75
    min_period: float = 4e-3
    max_period: float = 4.0
    image_features: list[str] = field(default_factory=list)
    state_dim: Optional[int] = None
    action_dim: Optional[int] = None
    normalization: dict = field(default_factory=dict)
    normalization_eps: float = 1e-8
    fake_image_token_id: Optional[int] = None
    global_image_token_id: Optional[int] = None

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            self.text_config = TextConfig.from_dict(self.text_config)
        if isinstance(self.vision_config, dict):
            self.vision_config = VisionConfig.from_dict(self.vision_config)
        if self.num_vlm_layers <= 0:
            self.num_vlm_layers = self.text_config.num_hidden_layers
        if self.num_vlm_layers > self.text_config.num_hidden_layers:
            raise ValueError("num_vlm_layers exceeds the SmolVLM2 text layers")
        if self.num_expert_layers > 0 and self.num_vlm_layers % self.num_expert_layers:
            raise ValueError("num_vlm_layers must be a multiple of num_expert_layers")
        if 0 < self.num_expert_layers < self.num_vlm_layers:
            multiple = self.num_vlm_layers // self.num_expert_layers
            if any(
                self.is_cross_attn_layer(i) != self.is_cross_attn_layer(i * multiple)
                for i in range(self.num_expert_layers)
            ):
                raise ValueError(
                    "A smaller action expert needs the same attention type in "
                    "paired layers; use self_attn_every_n_layers <= 0"
                )
        if self.n_action_steps > self.chunk_size:
            raise ValueError("n_action_steps cannot exceed chunk_size")
        if self.state_dim is not None and self.state_dim > self.max_state_dim:
            raise ValueError("state_dim exceeds max_state_dim")
        if self.action_dim is not None and self.action_dim > self.max_action_dim:
            raise ValueError("action_dim exceeds max_action_dim")
        if self.add_image_special_tokens and (
            self.fake_image_token_id is None or self.global_image_token_id is None
        ):
            raise ValueError("add_image_special_tokens needs the image token ids")
        for key, stats in self.normalization.items():
            mode = stats.get("mode", "IDENTITY")
            if mode not in NORMALIZATION_MODES:
                raise ValueError(f"Unsupported normalization mode for {key}: {mode}")

    def is_cross_attn_layer(self, layer_idx: int) -> bool:
        """Whether the expert attends to the cached VLM keys and values only
        (True) or jointly with its own tokens (False) in this layer."""
        if "cross" not in self.attention_mode:
            return False
        every = self.self_attn_every_n_layers
        return not (every > 0 and layer_idx % every == 0)

    @property
    def expert_hidden_size(self) -> int:
        return int(self.text_config.hidden_size * self.expert_width_multiplier)

    @property
    def expert_intermediate_size(self) -> int:
        # LeRobot's get_intermediate_size(): 2/3 * 4 * width, rounded up to 256.
        hidden = int(4 * int(2 * self.expert_hidden_size / 3))
        return 256 * ((hidden + 255) // 256)


__all__ = ["ModelConfig", "TextConfig", "VisionConfig"]
