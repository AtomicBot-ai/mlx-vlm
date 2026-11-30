# Copyright © 2026 Neywa Labs Inc.

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ..activations import swiglu
from ..pooling import EmbeddingOutput, normalize_embeddings
from ..rope_utils import apply_rotary_pos_emb_even_odd
from .config import ModelConfig


def _normalize(x):
    return normalize_embeddings(x.astype(mx.float32), eps=1e-12)


def _spatial_angles(dim, height, width, theta):
    freqs = theta ** (-mx.arange(0, dim, 2, dtype=mx.float32) / dim)
    rows = mx.repeat(mx.arange(height), width).astype(mx.float32)
    cols = mx.tile(mx.arange(width), height).astype(mx.float32)
    return mx.concatenate(
        [rows[:, None] * freqs[None, ::2], cols[:, None] * freqs[None, 1::2]],
        axis=-1,
    )


def _rotary_cos_sin(angles, batch_size):
    # Duplicate the half-width table to declare the full rotary dimension.
    shape = (batch_size, angles.shape[0], 2 * angles.shape[1])
    return tuple(
        mx.broadcast_to(mx.concatenate([value, value], axis=-1)[None], shape)
        for value in (mx.cos(angles), mx.sin(angles))
    )


def _temporal_angles(frames, height, width, dim, theta):
    half = dim // 2
    spatial = half // 3
    counts = (half - 2 * spatial, spatial, spatial)
    positions = (
        mx.repeat(mx.arange(frames), height * width),
        mx.tile(mx.repeat(mx.arange(height), width), frames),
        mx.tile(mx.arange(width), frames * height),
    )
    angles = mx.concatenate(
        [
            p[:, None].astype(mx.float32)
            * theta ** (-mx.arange(n, dtype=mx.float32) / max(n, 1))
            for p, n in zip(positions, counts)
        ],
        -1,
    )
    return mx.cos(angles)[None, None], mx.sin(angles)[None, None]


def _temporal_rotary(x, cos, sin):
    # The temporal tower instead rotates the two halves of each head.
    first, second = mx.split(x, 2, axis=-1)
    cos, sin = cos.astype(x.dtype), sin.astype(x.dtype)
    return mx.concatenate([first * cos - second * sin, first * sin + second * cos], -1)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        # Match the reference's cast before multiplying the learned scale.
        return mx.fast.rms_norm(x, None, self.eps) * self.weight


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class Attention(nn.Module):
    def __init__(self, dim, n_heads, head_dim):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

    def __call__(self, x, position_embeddings, mask=None):
        b, length, _ = x.shape
        q, k, v = [
            proj(x)
            .reshape(b, length, self.n_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        ]
        q, k = apply_rotary_pos_emb_even_odd(q, k, *position_embeddings)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, length, -1))


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, head_dim, hidden_dim, eps):
        super().__init__()
        self.input_layernorm = RMSNorm(dim, eps)
        self.self_attn = Attention(dim, n_heads, head_dim)
        self.post_attention_layernorm = RMSNorm(dim, eps)
        self.mlp = MLP(dim, hidden_dim)

    def __call__(self, x, position_embeddings, mask=None):
        x = x + self.self_attn(self.input_layernorm(x), position_embeddings, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.text_vocab_size, config.text_dim)
        self.layers = [
            TransformerBlock(
                config.text_dim,
                config.text_num_attention_heads,
                config.text_head_dim,
                config.text_intermediate_size,
                config.text_norm_eps,
            )
            for _ in range(config.text_num_hidden_layers)
        ]
        self.norm = RMSNorm(config.text_dim, config.text_norm_eps)
        self.text_projection = nn.Linear(
            config.text_dim, config.projection_dim, bias=False
        )

    def __call__(self, input_ids, attention_mask=None, *, normalize=True):
        b, length = input_ids.shape
        matches = input_ids == self.config.eos_token_id
        if not bool(mx.all(mx.any(matches, axis=-1))):
            raise ValueError(
                f"Every text must contain eos_token_id={self.config.eos_token_id}"
            )
        x = self.embed_tokens(input_ids)
        freqs = self.config.text_rope_theta ** (
            -mx.arange(0, self.config.text_head_dim, 2, dtype=mx.float32)
            / self.config.text_head_dim
        )
        angles = mx.arange(length, dtype=mx.float32)[:, None] * freqs[None]
        position_embeddings = _rotary_cos_sin(angles, b)
        mask = "causal"
        if attention_mask is not None:
            causal = mx.arange(length)[:, None] >= mx.arange(length)[None, :]
            mask = causal[None, None] & attention_mask[:, None, None, :].astype(
                mx.bool_
            )
        for layer in self.layers:
            x = layer(x, position_embeddings, mask)
        x = self.norm(x)
        pooled = x[mx.arange(b), mx.argmax(matches.astype(mx.int32), axis=-1)]
        embeds = self.text_projection(pooled)
        return _normalize(embeds) if normalize else embeds


class PatchMerger(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.spatial_merge_size = size
        self.merging_layer = nn.Linear(dim * size * size, dim, bias=False)

    def __call__(self, x, height, width):
        b, _, dim = x.shape
        s = self.spatial_merge_size
        # PyTorch unfold order: channels, kernel row, kernel column.
        x = x.reshape(b, height // s, s, width // s, s, dim)
        x = x.transpose(0, 1, 3, 5, 2, 4).reshape(b, -1, dim * s * s)
        return self.merging_layer(x)


class VisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_conv = nn.Conv2d(
            config.num_channels,
            config.vision_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.ln_pre = (
            RMSNorm(config.vision_dim, config.vision_norm_eps)
            if config.ln_pre
            else nn.Identity()
        )
        self.layers = [
            TransformerBlock(
                config.vision_dim,
                config.vision_num_attention_heads,
                config.vision_head_dim,
                config.vision_intermediate_size,
                config.vision_norm_eps,
            )
            for _ in range(config.vision_num_hidden_layers)
        ]
        self.pre_mm_projector_norm = RMSNorm(config.vision_dim, config.vision_norm_eps)
        self.patch_merger = PatchMerger(config.vision_dim, config.spatial_merge_size)
        self.contrastive_pre_norm = RMSNorm(config.vision_dim, config.vision_norm_eps)
        self.visual_projection = nn.Linear(
            config.vision_dim, config.projection_dim, bias=False
        )

    def encode_patches(self, pixels):
        unit = self.config.patch_size * self.config.spatial_merge_size
        if (
            pixels.ndim != 4
            or pixels.shape[1] != self.config.num_channels
            or any(side % unit for side in pixels.shape[-2:])
        ):
            raise ValueError(
                f"Expected (B, {self.config.num_channels}, H, W), with H and W multiples of {unit}"
            )
        x = self.patch_conv(
            pixels.transpose(0, 2, 3, 1).astype(self.patch_conv.weight.dtype)
        )
        b, height, width, dim = x.shape
        x = self.ln_pre(x.reshape(b, height * width, dim))
        angles = _spatial_angles(
            self.config.vision_head_dim, height, width, self.config.vision_rope_theta
        )
        position_embeddings = _rotary_cos_sin(angles, b)
        for layer in self.layers:
            x = layer(x, position_embeddings)
        x = self.patch_merger(self.pre_mm_projector_norm(x), height, width)
        s = self.config.spatial_merge_size
        return x, height // s, width // s

    def __call__(self, pixels):
        x, _, _ = self.encode_patches(pixels)
        return _normalize(
            self.visual_projection(mx.max(self.contrastive_pre_norm(x), axis=1))
        )


class TemporalMLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden_dim)
        self.c_proj = nn.Linear(hidden_dim, dim)

    def __call__(self, x):
        return self.c_proj(nn.gelu(self.c_fc(x)))


class TemporalBlock(nn.Module):
    def __init__(self, dim, heads, ratio):
        super().__init__()
        self.n_heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.mlp = TemporalMLP(dim, int(dim * ratio))

    def __call__(self, x, cos, sin):
        b, length, dim = x.shape
        h = self.norm1(x)
        q, k, v = [
            proj(h)
            .reshape(b, length, self.n_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        ]
        q, k = _temporal_rotary(q, cos, sin), _temporal_rotary(k, cos, sin)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5)
        x = x + self.out_proj(attn.transpose(0, 2, 1, 3).reshape(b, length, dim))
        return x + self.mlp(self.norm2(x))


class TemporalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.vision_dim // config.temporal_num_attention_heads
        self.rope_theta = config.temporal_rope_theta
        self.blocks = [
            TemporalBlock(
                config.vision_dim,
                config.temporal_num_attention_heads,
                config.temporal_mlp_ratio,
            )
            for _ in range(config.temporal_num_hidden_layers)
        ]
        self.norm = nn.LayerNorm(config.vision_dim)

    def __call__(self, x, height, width):
        frames, patches, dim = x.shape
        cos, sin = _temporal_angles(
            frames, height, width, self.head_dim, self.rope_theta
        )
        x = x.reshape(1, frames * patches, dim)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x).reshape(frames * patches, dim)


@dataclass
class ContrastiveOutput(EmbeddingOutput):
    image_embeds: Optional[mx.array] = None
    video_embeds: Optional[mx.array] = None
    logits_per_text: Optional[mx.array] = None
    logits_per_image: Optional[mx.array] = None
    logits_per_video: Optional[mx.array] = None


class Model(nn.Module):
    is_dual_encoder = True

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.text_model = TextModel(config)
        self.vision_model = VisionEncoder(config)
        self.temporal_encoder = (
            TemporalEncoder(config) if config.temporal_num_hidden_layers else None
        )
        self.logit_scale = mx.array([config.logit_scale_init])

    def get_text_features(self, input_ids, attention_mask=None, *, normalize=True):
        return self.text_model(input_ids, attention_mask, normalize=normalize)

    def get_image_features(self, pixel_values):
        if not isinstance(pixel_values, (list, tuple)):
            return self.vision_model(pixel_values)
        if not pixel_values:
            raise ValueError("At least one image is required")
        # Batch equal resolutions without padding or cross-image attention.
        groups = {}
        for i, image in enumerate(pixel_values):
            if image.ndim == 3:
                image = image[None]
            if image.shape[0] != 1:
                raise ValueError("Each image list entry must contain one image")
            groups.setdefault(image.shape, []).append((i, image))
        output = [None] * len(pixel_values)
        for group in groups.values():
            embeds = self.vision_model(mx.concatenate([image for _, image in group]))
            for j, (i, _) in enumerate(group):
                output[i] = embeds[j]
        return mx.stack(output)

    def get_video_features(self, videos):
        if self.temporal_encoder is None:
            raise ValueError("This checkpoint has no temporal encoder")
        if not isinstance(videos, (list, tuple)):
            if videos.ndim != 5:
                raise ValueError("Expected (B, T, C, H, W) videos")
            videos = list(videos)
        if not videos:
            raise ValueError("At least one video is required")
        output = []
        for frames in videos:
            if frames.ndim != 4 or frames.shape[0] == 0:
                raise ValueError("Each video must have shape (T, C, H, W) with T > 0")
            x, height, width = self.vision_model.encode_patches(frames)
            x = self.temporal_encoder(x, height, width)
            pooled = mx.max(self.vision_model.contrastive_pre_norm(x), axis=0)
            output.append(self.vision_model.visual_projection(pooled))
        return _normalize(mx.stack(output))

    def __call__(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        video_pixel_values=None,
        **kwargs,
    ):
        if pixel_values is not None and video_pixel_values is not None:
            raise ValueError("Pass images or videos, not both")
        output = ContrastiveOutput()
        if input_ids is not None:
            output.text_embeds = self.get_text_features(input_ids, attention_mask)
        visual = None
        if pixel_values is not None:
            visual = output.image_embeds = self.get_image_features(pixel_values)
        elif video_pixel_values is not None:
            visual = output.video_embeds = self.get_video_features(video_pixel_values)
        if output.text_embeds is not None and visual is not None:
            output.logits_per_text = mx.exp(self.logit_scale.astype(mx.float32)) * (
                output.text_embeds @ visual.T
            )
            if pixel_values is not None:
                output.logits_per_image = output.logits_per_text.T
            else:
                output.logits_per_video = output.logits_per_text.T
        if output.text_embeds is None and visual is None:
            raise ValueError("Text, images, or videos are required")
        return output

    def sanitize(self, weights):
        key = "vision_model.patch_conv.weight"
        if key in weights and weights[key].shape[1] == self.config.num_channels:
            weights = dict(weights)
            weights[key] = weights[key].transpose(0, 2, 3, 1)
        return weights

    @staticmethod
    def cast_predicate(path):
        return path != "logit_scale"

    @staticmethod
    def quant_predicate(path, module):
        # Keep both visual towers and final embedding projections in BF16.
        return path.startswith("text_model.") and "text_projection" not in path

    @property
    def layers(self):
        return self.text_model.layers
