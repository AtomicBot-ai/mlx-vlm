import mlx.core as mx
import mlx.nn as nn

from ..base import scaled_dot_product_attention
from ..molmo2.language import Molmo2Embedding


def rope(x, positions, theta):
    dim = x.shape[-1]
    freq = positions.astype(mx.float32)[..., None] / (
        theta ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim)
    )
    freq = mx.concatenate([freq, freq], axis=-1)
    a, b = mx.split(x.astype(mx.float32), 2, axis=-1)
    return (
        x.astype(mx.float32) * mx.cos(freq)
        + mx.concatenate([-b, a], axis=-1) * mx.sin(freq)
    ).astype(x.dtype)


class DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        h, d, k = (
            config.num_attention_heads,
            config.head_dim,
            config.num_key_value_heads,
        )
        self.att_proj = nn.Linear(config.hidden_size, (h + 2 * k) * d, bias=False)
        self.attn_out = nn.Linear(h * d, config.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(d, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(d, eps=config.rms_norm_eps)
        self.attn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ff_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ff_proj = nn.Linear(
            config.hidden_size, 2 * config.intermediate_size, bias=False
        )
        self.ff_out = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def __call__(self, x, positions, mask, cache):
        c = self.config
        b, n, _ = x.shape
        q, k, v = mx.split(
            self.att_proj(self.attn_norm(x)),
            [
                c.num_attention_heads * c.head_dim,
                (c.num_attention_heads + c.num_key_value_heads) * c.head_dim,
            ],
            axis=-1,
        )
        q = self.q_norm(q.reshape(b, n, -1, c.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(k.reshape(b, n, -1, c.head_dim)).transpose(0, 2, 1, 3)
        v = v.reshape(b, n, -1, c.head_dim).transpose(0, 2, 1, 3)
        q, k = rope(q, positions[:, None], c.rope_theta), rope(
            k, positions[:, None], c.rope_theta
        )
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        attn = scaled_dot_product_attention(
            q, k, v, cache, scale=c.head_dim**-0.5, mask=mask
        )
        x = x + self.attn_out(attn.transpose(0, 2, 1, 3).reshape(b, n, -1))
        value, gate = mx.split(self.ff_proj(self.ff_norm(x)), 2, axis=-1)
        return x + self.ff_out(nn.silu(gate) * value)


class TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.wte = Molmo2Embedding(
            config.vocab_size - config.additional_vocab_size,
            config.additional_vocab_size,
            config.hidden_size,
        )
        self.blocks = [DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        self.ln_f = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, x, positions, mask, cache=None):
        cache = cache if cache is not None else [None] * len(self.blocks)
        for block, layer_cache in zip(self.blocks, cache):
            x = block(x, positions, mask, layer_cache)
        return x
