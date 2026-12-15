import mlx.core as mx
import mlx.nn as nn

from ..qwen3.config import ModelConfig as Qwen3Config
from ..qwen3.language import TransformerBlock
from .config import AudioConfig


class AudioEncoder(nn.Module):
    """Two stride-2 convolutions followed by block-causal Qwen3 layers."""

    def __init__(self, config: AudioConfig):
        super().__init__()
        self.conv1 = nn.Conv1d(
            config.input_size, config.conv_dim, 3, stride=2, padding=1
        )
        self.conv2 = nn.Conv1d(
            config.conv_dim, config.encoder_dim, 3, stride=2, padding=1
        )
        self.block_size = config.block_causal_size
        args = Qwen3Config(
            model_type="qwen3",
            hidden_size=config.encoder_dim,
            num_hidden_layers=config.num_blocks,
            intermediate_size=config.intermediate_size,
            num_attention_heads=config.attention_heads,
            num_key_value_heads=config.kv_heads,
            head_dim=config.head_dim,
            rms_norm_eps=config.rms_norm_eps,
            rope_theta=config.rope_theta,
            max_position_embeddings=config.window_size,
            vocab_size=0,
            tie_word_embeddings=False,
        )
        self.layers = [TransformerBlock(args) for _ in range(config.num_blocks)]
        self.norm = nn.RMSNorm(config.encoder_dim, eps=config.rms_norm_eps)

    def __call__(self, features, lengths):
        x = features.astype(self.conv1.weight.dtype)
        for conv in (self.conv1, self.conv2):
            x = nn.gelu(conv(x).astype(mx.float32)).astype(x.dtype)
        positions = mx.arange(x.shape[1])
        blocks = positions // self.block_size
        valid = positions < ((lengths + 3) // 4)[:, None]
        mask = (blocks[:, None] >= blocks) & valid[:, None, None, :]
        for layer in self.layers:
            x = layer(x, mask)
        return mx.where(valid[..., None], self.norm(x), 0)


class AudioAdaptor(nn.Module):
    def __init__(self, config: AudioConfig, hidden_size: int):
        super().__init__()
        self.rate = config.adaptor_downsample_rate
        self.linear1 = nn.Linear(config.encoder_dim * self.rate, config.adaptor_ffn_dim)
        self.linear2 = nn.Linear(config.adaptor_ffn_dim, hidden_size)

    def __call__(self, x):
        batch, time, size = x.shape
        x = mx.pad(x, ((0, 0), (0, -time % self.rate), (0, 0)))
        x = x.reshape(batch, -1, size * self.rate)
        return self.linear2(nn.relu(self.linear1(x)))
