"""Ergo decoder with native MXFP4 experts and FP32 residual streams."""

import re
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ..base import (
    LanguageModelOutput,
    create_attention_mask,
    project_logits,
    scaled_dot_product_attention,
)
from ..cache import KVCache, RotatingKVCache
from ..switch_layers import SwitchLinear
from .config import ModelConfig, validate_sharding


class RMSNorm(nn.Module):
    def __init__(self, dims, eps):
        super().__init__()
        self.weight = mx.ones((dims,), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x):
        y = x.astype(mx.float32)
        y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + self.eps)
        return (y * self.weight.astype(mx.float32)).astype(x.dtype)


class ResidualGate(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.weight = mx.zeros((dims,), dtype=mx.float32)

    def __call__(self, branch, residual):
        w = self.weight.astype(mx.float32)
        gate = mx.sigmoid(w)
        residual_gate = mx.sqrt(1 + gate) * mx.exp(-0.5 * mx.logaddexp(w, 0))
        return gate * branch + residual_gate * residual


class Attention(nn.Module):
    def __init__(self, args, layer_idx):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = args.head_dim**-0.5
        self.is_global = (layer_idx + 1) % args.global_attention_every_n_layers == 0
        self.qk_scale = args.global_attention_scale
        self.qkv_proj = nn.Linear(
            args.hidden_size,
            (self.n_heads + 2 * self.n_kv_heads) * self.head_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, args.hidden_size, bias=False
        )
        self.q_norm = RMSNorm(self.head_dim, args.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, args.rms_norm_eps)
        self.rope = nn.RoPE(self.head_dim, traditional=True, base=args.rope_theta)

    def __call__(self, x, mask, cache):
        b, length, _ = x.shape
        q, k, v = mx.split(
            self.qkv_proj(x),
            [
                self.n_heads * self.head_dim,
                (self.n_heads + self.n_kv_heads) * self.head_dim,
            ],
            axis=-1,
        )
        q = self.q_norm(q.reshape(b, length, self.n_heads, self.head_dim)).swapaxes(
            1, 2
        )
        k = self.k_norm(k.reshape(b, length, self.n_kv_heads, self.head_dim)).swapaxes(
            1, 2
        )
        v = v.reshape(b, length, self.n_kv_heads, self.head_dim).swapaxes(1, 2)
        if self.is_global:
            if self.qk_scale is not None:
                scale = mx.array(self.qk_scale**0.5, dtype=q.dtype)
                q, k = q * scale, k * scale
        else:
            offset = cache.offset if cache is not None else 0
            q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        y = scaled_dot_product_attention(q, k, v, cache, self.scale, mask=mask)
        return self.o_proj(y.swapaxes(1, 2).reshape(b, length, -1))


class MLP(nn.Module):
    def __init__(self, args, dims):
        super().__init__()
        self.up_proj = nn.Linear(args.hidden_size, dims, bias=False)
        self.down_proj = nn.Linear(dims, args.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(mx.square(nn.relu(self.up_proj(x))))


class SharedExpert(MLP):
    def __init__(self, args):
        super().__init__(args, args.shared_intermediate_size)
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps)

    def __call__(self, x):
        return self.norm(super().__call__(x))


class Router(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.linear = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.e_score_correction_bias = mx.zeros((args.num_experts,), dtype=mx.float32)
        self.top_k = args.num_experts_per_tok
        self.scale = args.moe_routed_scaling_factor

    def __call__(self, x):
        # Round operands to the branch dtype, accumulate router logits in FP32.
        logits = (
            x.astype(mx.float32)
            @ self.linear.weight.astype(x.dtype).astype(mx.float32).T
        )
        scores = mx.sigmoid(logits)
        indices = mx.argpartition(
            scores + self.e_score_correction_bias, -self.top_k, axis=-1
        )[..., -self.top_k :]
        indices = mx.stop_gradient(indices)
        weights = mx.take_along_axis(scores, indices, axis=-1)
        weights = (
            weights / (mx.sum(weights, axis=-1, keepdims=True) + 1e-20) * self.scale
        )
        return indices, weights.astype(x.dtype).astype(mx.float32)


class Experts(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.up_proj = SwitchLinear(
            args.hidden_size, args.moe_intermediate_size, args.num_experts, bias=False
        )
        self.down_proj = SwitchLinear(
            args.moe_intermediate_size, args.hidden_size, args.num_experts, bias=False
        )
        self.post_expert_norm = nn.Module()
        self.post_expert_norm.weight = mx.ones(
            (args.num_experts, args.hidden_size), dtype=mx.float32
        )
        self.eps = args.rms_norm_eps

    def __call__(self, x, indices):
        y = self.up_proj(x[..., None, None, :], indices)
        y = self.down_proj(mx.square(nn.relu(y)), indices).squeeze(-2)
        dtype = y.dtype
        y = y.astype(mx.float32)
        y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + self.eps)
        return (y * self.post_expert_norm.weight[indices]).astype(dtype)


class MoE(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.gate = Router(args)
        self.experts = Experts(args)
        self.shared_experts = SharedExpert(args)
        self.sharding_group = None
        self.expert_start = 0
        self.expert_count = args.num_experts

    def __call__(self, x):
        indices, weights = self.gate(x)
        if self.sharding_group is not None:
            local = indices - self.expert_start
            owned = (local >= 0) & (local < self.expert_count)
            indices = mx.clip(local, 0, self.expert_count - 1)
            weights = mx.where(owned, weights, 0)
        y = mx.sum(
            self.experts(x, indices).astype(mx.float32) * weights[..., None], axis=-2
        )
        if self.sharding_group is not None:
            y = mx.distributed.all_sum(y, group=self.sharding_group)
        return y.astype(x.dtype) + self.shared_experts(x)


class DecoderLayer(nn.Module):
    def __init__(self, args, index):
        super().__init__()
        self.self_attn = Attention(args, index)
        self.mlp = (
            MLP(args, args.first_dense_intermediate_size)
            if index < args.num_dense_blocks
            else MoE(args)
        )
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            setattr(self, name, RMSNorm(args.hidden_size, args.rms_norm_eps))
        self.attention_residual_gate = ResidualGate(args.hidden_size)
        self.feedforward_residual_gate = ResidualGate(args.hidden_size)

    def __call__(self, x, mask, cache):
        dtype = self.self_attn.o_proj.weight.dtype
        y = self.self_attn(self.input_layernorm(x).astype(dtype), mask, cache)
        x = self.attention_residual_gate(
            self.post_attention_layernorm(y.astype(mx.float32)), x
        )
        y = self.mlp(self.pre_feedforward_layernorm(x).astype(dtype))
        return self.feedforward_residual_gate(
            self.post_feedforward_layernorm(y.astype(mx.float32)), x
        )


class ErgoModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps)
        self.window = args.local_attention_window

    def __call__(self, inputs, cache=None, inputs_embeds=None):
        x = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        x = x.astype(mx.float32)
        cache = [None] * len(self.layers) if cache is None else cache
        for layer, c in zip(self.layers, cache):
            mask = create_attention_mask(
                x, c, window_size=None if layer.self_attn.is_global else self.window
            )
            x = layer(x, mask, c)
        return self.norm(x)


class LanguageModel(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = ErgoModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs, cache=None, inputs_embeds=None, mask=None, **kwargs):
        x = self.model(inputs, cache=cache, inputs_embeds=inputs_embeds)
        # Vocabulary projection follows the reference's BF16 operands / FP32 output.
        x = x.astype(self.lm_head.weight.dtype).astype(mx.float32)
        return LanguageModelOutput(
            logits=project_logits(
                x,
                lambda h: h @ self.lm_head.weight.astype(mx.float32).T,
                kwargs.get("logits_to_keep", 0),
            )
        )

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            (
                KVCache()
                if layer.self_attn.is_global
                else RotatingKVCache(max_size=self.args.local_attention_window)
            )
            for layer in self.layers
        ]

    def shard(self, group: Optional[mx.distributed.Group] = None):
        group = group or mx.distributed.init()
        n, rank = group.size(), group.rank()
        validate_sharding(vars(self.args), n)
        if n == 1:
            return
        if any(
            isinstance(layer.mlp, MoE) and layer.mlp.sharding_group is not None
            for layer in self.layers
        ):
            raise ValueError("Ergo is already sharded")
        start = self.args.num_experts * rank // n
        end = self.args.num_experts * (rank + 1) // n
        count = end - start
        for layer in self.layers:
            if not isinstance(layer.mlp, MoE):
                continue
            moe = layer.mlp
            for projection in (moe.experts.up_proj, moe.experts.down_proj):
                for name in ("weight", "scales", "biases", "bias"):
                    if name in projection and projection[name] is not None:
                        projection[name] = mx.contiguous(projection[name][start:end])
            moe.experts.post_expert_norm.weight = mx.contiguous(
                moe.experts.post_expert_norm.weight[start:end]
            )
            mx.eval(moe.experts.parameters())
            mx.clear_cache()
            moe.expert_start, moe.expert_count = start, count
            moe.sharding_group = group


def sanitize(weights):
    """Convert Amazon's serving layout without dequantizing MXFP4 experts."""
    result = {}
    replacements = {
        ".attention_norm.": ".input_layernorm.",
        ".post_attention_norm.": ".post_attention_layernorm.",
        ".ffn_norm.": ".pre_feedforward_layernorm.",
        ".post_ffn_norm.": ".post_feedforward_layernorm.",
        ".post_attention_residual.scale": ".attention_residual_gate.weight",
        ".post_ffn_residual.scale": ".feedforward_residual_gate.weight",
        ".attention.wqkv.": ".self_attn.qkv_proj.",
        ".attention.wo.": ".self_attn.o_proj.",
        ".attention.q_norm.": ".self_attn.q_norm.",
        ".attention.k_norm.": ".self_attn.k_norm.",
        ".feed_forward.up.": ".mlp.up_proj.",
        ".feed_forward.down.": ".mlp.down_proj.",
        ".feed_forward.router_bias": ".mlp.gate.e_score_correction_bias",
        ".feed_forward.expert_output_norm.scale": ".mlp.experts.post_expert_norm.weight",
        ".feed_forward.shared_expert_output_norm.scale": ".mlp.shared_experts.norm.weight",
    }
    for key, value in weights.items():
        if key.startswith("language_model."):
            result[key] = value
            continue
        key = re.sub(r"^tok_embeddings\.", "model.embed_tokens.", key)
        key = re.sub(r"^norm\.", "model.norm.", key)
        key = re.sub(r"^output\.", "lm_head.", key)
        key = re.sub(r"^layers\.", "model.layers.", key)
        for old, new in replacements.items():
            key = key.replace(old, new)
        if key.endswith(".feed_forward.gate_kernel"):
            key = key.replace(".feed_forward.gate_kernel", ".mlp.gate.linear.weight")
            value = value.T
        for proj in ("up_proj", "down_proj"):
            if key.endswith(f".feed_forward.shared_{proj}"):
                key = key.replace(
                    f".feed_forward.shared_{proj}", f".mlp.shared_experts.{proj}.weight"
                )
                value = value.T
            elif key.endswith(f".feed_forward.{proj}_scale"):
                key = key.replace(
                    f".feed_forward.{proj}_scale", f".mlp.experts.{proj}.scales"
                )
            elif key.endswith(f".feed_forward.{proj}"):
                key = key.replace(
                    f".feed_forward.{proj}", f".mlp.experts.{proj}.weight"
                )
                value = (
                    value.view(mx.uint32)
                    if value.dtype == mx.uint8
                    else value.swapaxes(-1, -2)
                )
        result["language_model." + key] = value
    return result
