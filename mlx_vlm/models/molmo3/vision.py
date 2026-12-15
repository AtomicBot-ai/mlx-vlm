import math

import mlx.core as mx
import mlx.nn as nn

from ..molmo_point.molmo_point import AddPosEmbed, ImageProjectorMLP
from ..molmo_point.vision import ViTMLP


class Attention(nn.Module):
    def __init__(self, dim, heads, head_dim, out=True):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.wq, self.wk, self.wv = [nn.Linear(dim, heads * head_dim) for _ in range(3)]
        if out:
            self.wo = nn.Linear(heads * head_dim, dim)

    def __call__(self, x, kv=None, mask=None):
        kv = x if kv is None else kv
        q, k, v = [
            proj(t)
            .reshape(t.shape[0], t.shape[1], self.heads, self.head_dim)
            .transpose(0, 2, 1, 3)
            .astype(mx.float32)
            for proj, t in ((self.wq, x), (self.wk, kv), (self.wv, kv))
        ]
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=mask
        )
        out = (
            out.transpose(0, 2, 1, 3)
            .reshape(x.shape[0], x.shape[1], -1)
            .astype(x.dtype)
        )
        return self.wo(out) if hasattr(self, "wo") else out


class VisionBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attention = Attention(c.hidden_size, c.num_attention_heads, c.head_dim)
        self.feed_forward = ViTMLP(c.hidden_size, c.intermediate_size, c.hidden_act)
        self.attention_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.ffn_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def __call__(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.ffn_norm(x))


class VisionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config.vision_config
        self.positional_embedding = mx.zeros((c.grid_size**2, c.hidden_size))
        self.patch_embedding = nn.Linear(
            c.patch_size**2 * c.num_channels, c.hidden_size
        )
        self.resblocks = [
            VisionBlock(c)
            for _ in range(max(config.adapter_config.vision_feature_layer) + 1)
        ]

    def __call__(self, x):
        x = self.patch_embedding(x) + self.positional_embedding[None].astype(x.dtype)
        hidden = []
        for block in self.resblocks:
            x = block(x)
            hidden.append(x)
        return hidden


class Connector(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config.adapter_config
        dim = config.vision_config.hidden_size * len(c.vision_feature_layer)
        self.positional_embeddings = AddPosEmbed(dim, c.num_pooling_positions)
        self.image_pooling_2d = Attention(
            dim, c.num_attention_heads, c.head_dim, out=False
        )
        self.image_projector = ImageProjectorMLP(
            c.hidden_size, c.intermediate_size, c.text_hidden_size, "silu"
        )

    def __call__(self, features, valid):
        features = self.positional_embeddings(features)
        denom = mx.maximum(valid.astype(mx.float32).sum(-1), 1).astype(features.dtype)
        query = features.sum(-2, keepdims=True) / denom[:, None, None]
        pooled = self.image_pooling_2d(query, features, valid[:, None, None, :])
        return self.image_projector(pooled)[:, 0]


class SinusoidalPosEmbed(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.size = size
        self.proj = nn.Linear(size * 3, dim)

    def __call__(self, positions):
        div = mx.exp(
            mx.arange(0, self.size, 2, dtype=mx.float32)
            * (-math.log(10000.0) / self.size)
        )
        angles = positions.astype(mx.float32)[..., None] * div
        emb = mx.stack([mx.sin(angles), mx.cos(angles)], -1)
        return self.proj(
            emb.reshape(*positions.shape[:-1], -1).astype(self.proj.weight.dtype)
        )
