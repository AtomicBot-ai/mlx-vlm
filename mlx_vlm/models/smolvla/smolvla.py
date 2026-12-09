"""SmolVLA: a SmolVLM2 backbone with a flow-matching action expert.

Port of LeRobot's ``VLAFlowMatching`` and ``SmolVLMWithExpertModel``
(``lerobot/policies/smolvla``). The VLM encodes the camera images, the task
and the robot state into a prefix whose keys and values are cached once; the
action expert then denoises a chunk of actions over ``num_steps`` Euler
steps, attending to the prefix through interleaved self- and cross-attention
layers.
"""

import math
import re
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..base import check_array_shape
from ..idefics3.idefics3 import Idefics3Connector
from ..idefics3.vision import VisionModel
from ..mlp import SwiGLUMLP
from .config import ModelConfig, TextConfig

# Unused by the policy: the VLM's LM head and HF's precomputed buffers.
_UNUSED_WEIGHTS = re.compile(r"(^vlm_with_expert\.vlm\.lm_head\.|position_ids$)")
_TEXT_LAYER = re.compile(r"^vlm_with_expert\.vlm\.model\.text_model\.layers\.(\d+)\.")


def apply_rope(x: mx.array, positions: mx.array, max_wavelength: float = 10_000):
    """Rotate ``x`` (B, L, H, D) by integer ``positions`` (B, L).

    SmolVLA uses its own rotary embedding (half-split, base 10k, computed in
    float32) instead of the backbone's ``rope_theta``, with explicit positions
    so padded language tokens repeat the previous position.
    """
    dtype = x.dtype
    x = x.astype(mx.float32)
    half = x.shape[-1] // 2
    exponents = (2.0 / x.shape[-1]) * mx.arange(half, dtype=mx.float32)
    timescale = max_wavelength**exponents
    radians = positions[..., None].astype(mx.float32) / timescale[None, None, :]
    radians = radians[..., None, :]
    sin, cos = mx.sin(radians), mx.cos(radians)
    x1, x2 = x[..., :half], x[..., half:]
    out = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return out.astype(dtype)


def make_att_2d_masks(pad_masks: mx.array, att_masks: mx.array) -> mx.array:
    """big_vision prefix-LM masks: a token attends to valid tokens whose
    cumulative ``att_masks`` value is not larger than its own."""
    cumsum = mx.cumsum(att_masks.astype(mx.int32), axis=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att_2d & pad_2d


def sinusoidal_time_embedding(
    time: np.ndarray, dimension: int, min_period: float, max_period: float
) -> mx.array:
    """Sine-cosine embedding of the flow-matching time, computed in float64
    like openpi and returned as float32."""
    if dimension % 2:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    fraction = np.linspace(0.0, 1.0, dimension // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** fraction
    scaling = 1.0 / period * 2 * math.pi
    angles = np.asarray(time, dtype=np.float64)[..., None] * scaling
    embedding = np.concatenate([np.sin(angles), np.cos(angles)], axis=-1)
    return mx.array(embedding.astype(np.float32))


def _concat(cached: mx.array, new: mx.array) -> mx.array:
    """Append suffix keys or values to the prefix cache, promoting like torch."""
    dtype = mx.float32 if mx.float32 in (cached.dtype, new.dtype) else new.dtype
    return mx.concatenate([cached.astype(dtype), new.astype(dtype)], axis=1)


def _compute_dtype(linear: nn.Module):
    """dtype a projection's input is cast to (the weight's, or the scales')."""
    return getattr(linear, "scales", linear.weight).dtype


class RMSNorm(nn.Module):
    """Llama RMSNorm with transformers' rounding: normalize in float32, cast
    back to the input dtype, then scale by the weight."""

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        h = x.astype(mx.float32)
        h = h * mx.rsqrt(mx.mean(h * h, axis=-1, keepdims=True) + self.eps)
        return self.weight * h.astype(x.dtype)


class MLP(SwiGLUMLP):
    def __call__(self, x: mx.array) -> mx.array:
        gate = self.gate_proj(x)
        # SiLU in float32 with one rounding, like torch's reduced-precision kernels.
        gate = nn.silu(gate.astype(mx.float32)).astype(gate.dtype)
        return self.down_proj(gate * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim, kv_in=None):
        super().__init__()
        self.head_dim = head_dim
        kv_in = hidden_size if kv_in is None else kv_in
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(kv_in, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(kv_in, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def project(self, x: mx.array):
        """Queries, keys and values (B, L, H, D) of a normalized hidden state."""
        x = x.astype(_compute_dtype(self.q_proj))
        shape = (*x.shape[:-1], -1, self.head_dim)
        return (
            self.q_proj(x).reshape(shape),
            self.k_proj(x).reshape(shape),
            self.v_proj(x).reshape(shape),
        )


class DecoderLayer(nn.Module):
    """A Llama decoder layer whose attention is driven by ``VLMWithExpert``."""

    def __init__(self, config: TextConfig, hidden_size, intermediate_size, kv_in=None):
        super().__init__()
        head_dim = config.head_dim or config.hidden_size // config.num_attention_heads
        self.self_attn = Attention(
            hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            head_dim,
            kv_in,
        )
        self.mlp = MLP(hidden_size, intermediate_size)
        self.input_layernorm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def finish(self, attention: mx.array, residual: mx.array) -> mx.array:
        """Output projection, residuals and MLP after the attention mixing."""
        attention = attention.astype(_compute_dtype(self.self_attn.o_proj))
        # LeRobot adds the residuals in place, keeping the projection's dtype.
        out = self.self_attn.o_proj(attention)
        h = (out + residual).astype(out.dtype)
        out = self.mlp(self.post_attention_layernorm(h))
        return (out + h).astype(out.dtype)


class TextModel(nn.Module):
    def __init__(self, config: TextConfig, num_layers: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            DecoderLayer(config, config.hidden_size, config.intermediate_size)
            for _ in range(num_layers)
        ]
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class ExpertModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        text = config.text_config
        head_dim = text.head_dim or text.hidden_size // text.num_attention_heads
        vlm_kv = text.num_key_value_heads * head_dim
        num_layers = (
            config.num_expert_layers
            if config.num_expert_layers > 0
            else config.num_vlm_layers
        )
        self.layers = [
            DecoderLayer(
                text,
                config.expert_hidden_size,
                config.expert_intermediate_size,
                kv_in=vlm_kv if config.is_cross_attn_layer(i) else None,
            )
            for i in range(num_layers)
        ]
        self.norm = RMSNorm(config.expert_hidden_size, eps=text.rms_norm_eps)


class VLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.vision_model = VisionModel(config.vision_config)
        # SigLIP's final norm uses the config epsilon (the shared vision tower
        # defaults to 1e-5).
        self.vision_model.post_layernorm = nn.LayerNorm(
            config.vision_config.hidden_size, eps=config.vision_config.layer_norm_eps
        )
        self.connector = Idefics3Connector(config)
        self.text_model = TextModel(config.text_config, config.num_vlm_layers)


class VLMContainer(nn.Module):
    """Keeps LeRobot's ``vlm.model.*`` parameter paths."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.model = VLM(config)


class VLMWithExpert(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.vlm = VLMContainer(config)
        self.lm_expert = ExpertModel(config)
        text = config.text_config
        self.num_heads = text.num_attention_heads
        self.num_kv_heads = text.num_key_value_heads
        self.head_dim = text.head_dim or text.hidden_size // text.num_attention_heads

    @property
    def text_model(self) -> TextModel:
        return self.vlm.model.text_model

    def expert_layer(self, layer_idx: int) -> Optional[DecoderLayer]:
        """The expert layer paired with a VLM layer, or None when a smaller
        expert skips it (LeRobot's ``get_model_layers``)."""
        num_vlm = len(self.text_model.layers)
        multiple = num_vlm // len(self.lm_expert.layers)
        if multiple > 0 and layer_idx > 0 and layer_idx % multiple:
            return None
        return self.lm_expert.layers[layer_idx // multiple if multiple else layer_idx]

    def embed_image(self, pixel_values: mx.array) -> mx.array:
        """Image tokens (B, N, hidden) from preprocessed channel-last pixels."""
        vision = self.vlm.model.vision_model
        pixel_values = pixel_values.astype(
            vision.embeddings.patch_embedding.weight.dtype
        )
        patch = vision.embeddings.patch_size
        batch, height, width, _ = pixel_values.shape
        grid = (height // patch, width // patch)
        native = vision.embeddings.num_patches_per_side
        # At other resolutions SmolVLM buckets patches across the trained grid.
        mask = (
            None
            if grid == (native, native)
            else mx.ones((batch, *grid), dtype=mx.bool_)
        )
        hidden, *_ = vision(pixel_values, patch_attention_mask=mask)
        return self.vlm.model.connector(hidden)

    def attend(self, queries, keys, values, mask):
        """Eager attention in float32 with grouped KV heads, as in LeRobot."""
        groups = self.num_heads // self.num_kv_heads
        queries = queries.astype(mx.float32).transpose(0, 2, 1, 3)
        keys = mx.repeat(keys.astype(mx.float32), groups, axis=2).transpose(0, 2, 3, 1)
        values = mx.repeat(values, groups, axis=2).transpose(0, 2, 1, 3)
        scores = (queries @ keys) * self.head_dim**-0.5
        scores = mx.where(mask[:, None], scores, mx.finfo(mx.float32).min)
        probs = mx.softmax(scores, axis=-1).astype(values.dtype)
        out = (probs @ values).transpose(0, 2, 1, 3)
        return out.reshape(*out.shape[:2], -1)

    def prefill(self, embeds: mx.array, mask: mx.array, positions: mx.array):
        """Run the VLM over the prefix and return each layer's rotated keys and
        values, which the action expert reuses at every denoising step."""
        cache = []
        hidden = embeds
        for layer in self.text_model.layers:
            q, k, v = layer.self_attn.project(layer.input_layernorm(hidden))
            q, k = apply_rope(q, positions), apply_rope(k, positions)
            cache.append((k, v))
            hidden = layer.finish(self.attend(q, k, v, mask), hidden)
        return cache

    def denoise(self, embeds, cache, mask, positions):
        """Run the action expert over the suffix with the prefix cache.

        ``mask`` is (B, suffix, prefix + suffix) and ``positions`` continue the
        prefix positions. Cross-attention layers project the cached VLM keys
        and values with the expert's own projections, and start the expert
        query positions at zero.
        """
        hidden = embeds
        prefix_len = cache[0][0].shape[1]
        for layer_idx, (cached_k, cached_v) in enumerate(cache):
            layer = self.expert_layer(layer_idx)
            if layer is None:
                continue
            x = layer.input_layernorm(hidden)
            if self.config.is_cross_attn_layer(layer_idx):
                x = x.astype(_compute_dtype(layer.self_attn.q_proj))
                q = layer.self_attn.q_proj(x).reshape(*x.shape[:-1], -1, self.head_dim)
                flat_shape = (*cached_k.shape[:2], -1)
                k_in = cached_k.reshape(flat_shape)
                v_in = cached_v.reshape(flat_shape)
                k = layer.self_attn.k_proj(
                    k_in.astype(_compute_dtype(layer.self_attn.k_proj))
                ).reshape(*flat_shape[:2], -1, self.head_dim)
                v = layer.self_attn.v_proj(
                    v_in.astype(_compute_dtype(layer.self_attn.v_proj))
                ).reshape(*flat_shape[:2], -1, self.head_dim)
                q = apply_rope(q, positions - positions.min(axis=1, keepdims=True))
                attention = self.attend(q, k, v, mask[:, :, :prefix_len])
            else:
                q, k, v = layer.self_attn.project(x)
                q, k = apply_rope(q, positions), apply_rope(k, positions)
                k = _concat(cached_k, k)
                v = _concat(cached_v, v)
                attention = self.attend(q, k, v, mask)
            hidden = layer.finish(attention, hidden)
        return self.lm_expert.norm(hidden)


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.model_type = config.model_type
        self.config = config
        self.vlm_with_expert = VLMWithExpert(config)
        text_hidden = config.text_config.hidden_size
        expert_hidden = config.expert_hidden_size
        self.state_proj = nn.Linear(config.max_state_dim, text_hidden)
        self.action_in_proj = nn.Linear(config.max_action_dim, expert_hidden)
        self.action_out_proj = nn.Linear(expert_hidden, config.max_action_dim)
        self.action_time_mlp_in = nn.Linear(2 * expert_hidden, expert_hidden)
        self.action_time_mlp_out = nn.Linear(expert_hidden, expert_hidden)

    def embed_prefix(self, images, image_masks, lang_tokens, lang_masks, state):
        """Embed cameras, task tokens and state into the VLM prefix.

        Args:
            images: list of preprocessed (B, H, W, 3) camera arrays.
            image_masks: list of (B,) bool arrays, False for empty cameras.
            lang_tokens, lang_masks: (B, T) token ids and attention mask.
            state: (B, max_state_dim) normalized, zero-padded state.

        Returns:
            Embeddings (B, P, hidden), padding mask (B, P) and the prefix-LM
            ``att_masks`` (B, P): images and language attend to each other,
            the state token only to what precedes it.
        """
        wrapper = self.vlm_with_expert
        embed_tokens = wrapper.text_model.embed_tokens
        batch = state.shape[0]
        embeds, pad_masks, att_masks = [], [], []

        def add(embedding, mask, att):
            embeds.append(embedding)
            pad_masks.append(mask)
            att_masks.extend([att] * embedding.shape[1])

        def special(token_ids):
            embedding = embed_tokens(mx.array(token_ids))[None]
            embedding = mx.broadcast_to(embedding, (batch, *embedding.shape[1:]))
            return embedding, mx.ones(embedding.shape[:2], dtype=mx.bool_)

        for image, image_mask in zip(images, image_masks):
            if self.config.add_image_special_tokens:
                add(
                    *special(
                        [
                            self.config.fake_image_token_id,
                            self.config.global_image_token_id,
                        ]
                    ),
                    0,
                )
            image_embeds = wrapper.embed_image(image)
            scale = mx.array(image_embeds.shape[-1] ** 0.5, dtype=image_embeds.dtype)
            image_embeds = image_embeds * scale
            add(
                image_embeds,
                mx.broadcast_to(image_mask[:, None], image_embeds.shape[:2]),
                0,
            )
            if self.config.add_image_special_tokens:
                add(*special([self.config.fake_image_token_id]), 0)

        lang_embeds = embed_tokens(lang_tokens)
        lang_embeds = lang_embeds * math.sqrt(lang_embeds.shape[-1])
        add(lang_embeds, lang_masks.astype(mx.bool_), 0)

        state_embeds = self.state_proj(state)[:, None, :]
        add(state_embeds, mx.ones(state_embeds.shape[:2], dtype=mx.bool_), 1)

        dtype = mx.float32 if any(e.dtype == mx.float32 for e in embeds) else None
        if dtype is not None:
            embeds = [e.astype(dtype) for e in embeds]
        embeds = mx.concatenate(embeds, axis=1)
        pad_masks = mx.concatenate(pad_masks, axis=1)
        att_masks = mx.array(att_masks, dtype=mx.bool_)[None]

        if embeds.shape[1] < self.config.prefix_length:
            extra = self.config.prefix_length - embeds.shape[1]
            embeds = mx.pad(embeds, [(0, 0), (0, extra), (0, 0)])
            pad_masks = mx.pad(pad_masks, [(0, 0), (0, extra)])
            att_masks = mx.pad(att_masks, [(0, 0), (0, extra)])
        return embeds, pad_masks, mx.broadcast_to(att_masks, pad_masks.shape)

    def embed_suffix(self, noisy_actions: mx.array, time: np.ndarray) -> mx.array:
        """Fuse the noisy action chunk with the flow-matching time (B,)."""
        action_embeds = self.action_in_proj(noisy_actions)
        time_embeds = sinusoidal_time_embedding(
            time,
            self.config.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
        ).astype(action_embeds.dtype)
        time_embeds = mx.broadcast_to(time_embeds[:, None, :], action_embeds.shape)
        fused = self.action_time_mlp_in(
            mx.concatenate([action_embeds, time_embeds], axis=-1)
        )
        return self.action_time_mlp_out(nn.silu(fused))

    def sample_actions(
        self,
        images,
        image_masks,
        lang_tokens,
        lang_masks,
        state,
        noise: Optional[mx.array] = None,
        num_steps: Optional[int] = None,
    ) -> mx.array:
        """Denoise a normalized action chunk (B, chunk_size, max_action_dim).

        Integrates the flow from ``noise`` (standard normal when omitted) at
        t=1 to the actions at t=0 with ``num_steps`` Euler steps.
        """
        config = self.config
        batch = state.shape[0]
        shape = (batch, config.chunk_size, config.max_action_dim)
        if noise is None:
            noise = mx.random.normal(shape)
        elif tuple(noise.shape) != shape:
            raise ValueError(f"noise must have shape {shape}, got {noise.shape}")
        num_steps = config.num_steps if num_steps is None else num_steps
        if num_steps < 1:
            raise ValueError("num_steps must be at least 1")

        prefix, prefix_pad, prefix_att = self.embed_prefix(
            images, image_masks, lang_tokens, lang_masks, state
        )
        prefix_positions = mx.cumsum(prefix_pad.astype(mx.int32), axis=1) - 1
        cache = self.vlm_with_expert.prefill(
            prefix, make_att_2d_masks(prefix_pad, prefix_att), prefix_positions
        )

        chunk = config.chunk_size
        suffix_pad = mx.ones((batch, chunk), dtype=mx.bool_)
        mask = mx.concatenate(
            [
                mx.broadcast_to(
                    prefix_pad[:, None, :], (batch, chunk, prefix.shape[1])
                ),
                make_att_2d_masks(suffix_pad, suffix_pad),
            ],
            axis=2,
        )
        positions = prefix_pad.astype(mx.int32).sum(axis=1, keepdims=True) + mx.arange(
            chunk
        )

        x = noise.astype(mx.float32)
        dt = -1.0 / num_steps
        for step in range(num_steps):
            time = np.full((batch,), 1.0 + step * dt, dtype=np.float32)
            suffix = self.embed_suffix(x, time)
            out = self.vlm_with_expert.denoise(suffix, cache, mask, positions)
            velocity = self.action_out_proj(out[:, -chunk:].astype(mx.float32))
            x = x + dt * velocity
            mx.eval(x)
        return x

    def sanitize(self, weights):
        """Map a LeRobot ``model.safetensors`` onto this module.

        Drops the ``model.`` prefix, the unused LM head and any VLM text layer
        beyond ``num_vlm_layers``, and moves the patch-embedding kernel to
        channel-last. Already converted weights pass through unchanged.
        """
        sanitized = {}
        for key, value in weights.items():
            key = key.removeprefix("model.").removeprefix("_orig_mod.")
            if _UNUSED_WEIGHTS.search(key):
                continue
            layer = _TEXT_LAYER.match(key)
            if layer and int(layer.group(1)) >= self.config.num_vlm_layers:
                continue
            if key.endswith("patch_embedding.weight") and not check_array_shape(value):
                value = value.transpose(0, 2, 3, 1)
            sanitized[key] = value
        return sanitized
