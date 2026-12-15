from dataclasses import dataclass

from ..base import BaseModelConfig
from ..qwen3_5.config import TextConfig


@dataclass
class AudioConfig(BaseModelConfig):
    input_size: int = 128
    conv_dim: int = 1280
    encoder_dim: int = 1536
    num_blocks: int = 5
    attention_heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 4608
    block_causal_size: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    adaptor_downsample_rate: int = 4
    adaptor_ffn_dim: int = 2048
    adaptor_num_layers: int = 0
    window_size: int = 6000
    max_windows_per_batch: int = 48
    bin_threshold: int = 200


@dataclass
class ModelConfig(BaseModelConfig):
    text_config: TextConfig
    audio_config: AudioConfig
    variant: str
    model_type: str = "qwen_audio_jev"
    release_model_name: str = "qwen-audio-3.1-jev-tiny"
    max_choice_options: int = 64
    max_score_levels: int = 10

    def __post_init__(self):
        if self.variant != "tiny":
            raise ValueError("mlx-vlm supports the Tiny variant of Qwen-Audio-Jev")
        if isinstance(self.text_config, dict):
            self.text_config = TextConfig.from_dict(self.text_config)
        if isinstance(self.audio_config, dict):
            self.audio_config = AudioConfig.from_dict(self.audio_config)
        if self.audio_config.adaptor_num_layers:
            raise ValueError("Jev Tiny expects a projection-only audio adaptor")
