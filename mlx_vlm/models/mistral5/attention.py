import math

import mlx.core as mx
import mlx.nn as nn

from ..base import create_attention_mask, create_ssm_mask
from ..cache import create_causal_mask
from ..gated_delta import gated_delta_kernel, gated_delta_ops
from .config import TextConfig
from .gdp import causal_silu, grouped_update, unit


class Linear(nn.Linear):
    """Match single-token GEMV accumulation for short verification blocks."""

    def __call__(self, x):
        if x.ndim != 3 or x.shape[1] > 8 or x.shape[:2] == (1, 1):
            return super().__call__(x)

        # The number of active rows can change partway through a draft
        # block. Keep each projection independent of both batch and time.
        b, n, d = x.shape
        if mx.default_device() == mx.cpu or d >= 16 * self.weight.shape[0]:
            # Metal uses a different reduction for very narrow outputs
            # such as decay and beta. Match its single-vector path.
            project = super().__call__
            rows = mx.split(x.reshape(b * n, 1, d), b * n, axis=0)
            return mx.concatenate([project(row) for row in rows]).reshape(b, n, -1)

        rows = mx.zeros((b, n), mx.uint32)
        out = mx.gather_mm(x[..., None, :], self.weight.T, rhs_indices=rows).squeeze(-2)
        return out + self.bias if "bias" in self else out


def round_fp8(x, group_size=32, scale=None):
    """E4M3 round-trip using a power-of-two scale per block."""
    blocks = x.astype(mx.float32).reshape(*x.shape[:-1], -1, group_size)
    if scale is None:
        amax = mx.max(mx.abs(blocks), axis=-1)
        scale = mx.power(2.0, mx.ceil(mx.log2(mx.maximum(amax / 448, 2.0**-126))))
    scale = scale[..., None]
    values = mx.to_fp8(mx.clip(blocks / scale, -448, 448))
    return (mx.from_fp8(values, mx.float32) * scale).reshape(x.shape).astype(x.dtype)


class GatedDeltaProduct(nn.Module):
    """Each token decays the state once, applies R updates, then reads it."""

    def __init__(self, config: TextConfig):
        super().__init__()
        args = config.gdp
        self.h = args["n_qk_heads"]
        self.dk = args["qk_head_dim"]
        self.dv = args["v_head_dim"]
        self.r = args["num_householder"]
        self.width = args["conv_kernel_size"]
        self.lower_bound = args["decay"]["lower_bound"]
        self.eps = config.rms_norm_eps
        d = config.hidden_size
        self.q_size = self.h * self.dk
        self.k_size = self.q_size * self.r
        out = self.h * self.dv
        channels = self.q_size + self.k_size + out * self.r
        self.qkv = Linear(d, channels, bias=False)
        self.conv = nn.Conv1d(
            channels, channels, self.width, groups=channels, bias=False
        )
        self.wo_gate = Linear(d, out, bias=False)
        self.w_decay = Linear(d, self.h, bias=False)
        self.w_beta = Linear(d, self.h * self.r, bias=False)
        self.A_log = mx.zeros((self.h,))
        self.dt_bias = mx.zeros((self.h,))
        self.o_norm = mx.ones((out,))
        self.wo = Linear(out, d, bias=False)

    def __call__(self, x, cache=None, padding_mask=None):
        b, n, _ = x.shape
        mask = create_ssm_mask(x, cache)
        if padding_mask is not None:
            current = padding_mask[:, -n:]
            mask = current if mask is None else mask & current
        qkv = self.qkv(x)
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        history, state = cache.state if cache is not None else (None, None)
        if history is None:
            history = mx.zeros((b, self.width - 1, qkv.shape[-1]), x.dtype)
        conv_input = mx.concatenate([history, qkv], axis=1)
        if cache is not None:
            if cache.lengths is None and padding_mask is None:
                cache[0] = mx.contiguous(conv_input[:, n:])
            else:
                # Keep the convolution window ending at the last real token.
                # An all-padding chunk must leave the previous window intact.
                if padding_mask is not None:
                    end = mx.max(mx.where(mask, mx.arange(1, n + 1), 0), axis=1)
                else:
                    end = mx.clip(cache.lengths, 0, n)
                idx = end[:, None] + mx.arange(self.width - 1)
                cache[0] = mx.take_along_axis(conv_input, idx[..., None], axis=1)
            cache.advance(n)
        q, k, v = mx.split(
            causal_silu(conv_input, self.conv.weight),
            [self.q_size, self.q_size + self.k_size],
            axis=-1,
        )
        q = q.reshape(b, n, self.h, self.dk)
        k = k.reshape(b, n, self.h, self.r, self.dk).swapaxes(2, 3).flatten(1, 2)
        v = v.reshape(b, n, self.h, self.r, self.dv).swapaxes(2, 3).flatten(1, 2)
        beta = self.w_beta(x).reshape(b, n, self.h, self.r).swapaxes(2, 3).flatten(1, 2)
        beta = mx.sigmoid(beta.astype(mx.float32))
        dt = self.w_decay(x).astype(mx.float32) + self.dt_bias
        dt = mx.where(dt <= 20, mx.log(1 + mx.exp(dt)), dt)
        log_g = -mx.exp(self.A_log.astype(mx.float32)) * dt
        if self.lower_bound is not None:
            log_g = mx.maximum(log_g, self.lower_bound)
        if mask is not None:
            mask = mx.repeat(mask, self.r, axis=1)
        if state is None:
            state = mx.zeros((b, self.h, self.dv, self.dk), mx.float32)
        q = mx.repeat(unit(q), self.r, axis=1)
        k = unit(k)
        padding = [(0, 0), (0, 0), (0, self.r - 1), (0, 0)]
        if n > 8:
            g = mx.pad(log_g[:, :, None], padding).flatten(1, 2)
            y, state = grouped_update(q, k, v, g, beta, state, mask)
        else:
            # Verification and rollback must follow the single-token recurrence.
            g = mx.pad(mx.exp(log_g)[:, :, None], padding, constant_values=1).flatten(
                1, 2
            )
            use_kernel = (
                mx.default_device() == mx.gpu
                and mx.metal.is_available()
                and self.dk % 32 == 0
                and self.dv % 4 == 0
            )
            update = gated_delta_kernel if use_kernel else gated_delta_ops
            y, state = update(q * self.dk**-0.5, k, v, g, beta, state, mask)
        if cache is not None:
            cache[1] = state
        y = y[:, self.r - 1 :: self.r].reshape(b, n, -1)
        # Mamba2 gates before the per-value-head RMSNorm.
        gated = y.astype(mx.float32) * nn.silu(self.wo_gate(x).astype(mx.float32))
        normed = mx.fast.rms_norm(gated.reshape(b, n, self.h, self.dv), None, self.eps)
        return self.wo((normed.flatten(2) * self.o_norm).astype(x.dtype))


class Indexer(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        args = config.dsa
        self.heads = args["n_heads"]
        self.dim = args["head_dim"]
        self.fp8 = args.get("fp8_indexer", False)
        self.q_input_norm = nn.LayerNorm(d, eps=args["norm_eps"])
        self.wq_b = Linear(d, self.heads * self.dim, bias=False)
        self.wk = Linear(d, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=args["norm_eps"])
        self.weights_proj = Linear(d, self.heads, bias=False)

    def keys(self, x):
        k = self.k_norm(self.wk(x))
        return round_fp8(k, self.dim) if self.fp8 else k

    def __call__(self, x, keys):
        q = self.q_input_norm(x)
        q = self.wq_b(q)
        q = q.reshape(*x.shape[:2], self.heads, self.dim)
        if self.fp8:
            q = round_fp8(q, self.dim)
        scores = nn.relu(q @ keys.swapaxes(-1, -2))
        weights = (
            self.weights_proj(x).astype(mx.float32) * (self.dim * self.heads) ** -0.5
        )
        return (scores * weights[..., None]).sum(axis=2)


def _single_tile_attention(q, k, v, mask):
    """Match the 64-key MQA tile, rounding probabilities before multiplying V."""
    _, n, _, d = q.shape
    length = k.shape[2]
    qf = q.swapaxes(1, 2).astype(mx.float32)
    scores = (qf @ k.astype(mx.float32).swapaxes(-1, -2)) * (
        d**-0.5 * math.log2(math.e)
    )
    if isinstance(mask, str):
        mask = mx.arange(length) <= mx.arange(length - n, length)[:, None]
    if mask is not None:
        scores = (
            mx.where(mask, scores, -mx.inf) if mask.dtype == mx.bool_ else scores + mask
        )
    maximum = scores.max(-1, keepdims=True)
    maximum = mx.where(mx.isfinite(maximum), maximum, 0)
    weights = mx.exp((scores - maximum) * math.log(2))
    values = weights.astype(q.dtype).astype(mx.float32) @ v.astype(mx.float32)
    # A fully padded row has no visible keys. All other sums are at least one.
    denom = mx.maximum(1, weights.sum(-1, keepdims=True))
    return (values / denom).astype(q.dtype).swapaxes(1, 2)


def _key_validity(cache, padding_mask, batch, n, length):
    # A caller may supply the entire mask or just this prefill chunk.
    # Batch caches already track their prefix across row selection and merging.
    previous = getattr(cache, "key_validity", None)
    if padding_mask is None and previous is None:
        return None
    if padding_mask is None:
        padding_mask = mx.ones((batch, n), mx.bool_)
    if padding_mask.shape[1] >= length:
        valid = padding_mask[:, -length:]
    else:
        prefix = length - n
        if previous is None:
            previous = mx.ones((batch, prefix), mx.bool_)
        valid = mx.concatenate([previous[:, :prefix], padding_mask[:, -n:]], axis=1)
    if cache is not None and not hasattr(cache, "left_padding"):
        cache.key_validity = valid
    return valid


class SparseAttention(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        d = config.hidden_size
        self.heads = config.num_attention_heads
        self.dim = config.head_dim
        self.topk = config.dsa["topk"]
        self.fp8 = config.dsa.get("fp8_kv_cache", False)
        self.wq = Linear(d, self.heads * self.dim, bias=False)
        self.wk = Linear(d, self.dim, bias=False)
        self.wv = Linear(d, self.dim, bias=False)
        self.wo = Linear(self.heads * self.dim, d, bias=False)
        self.indexer = Indexer(config)

    def __call__(self, x, cache=None, padding_mask=None):
        b, n, _ = x.shape
        q = self.wq(x).reshape(b, n, self.heads, self.dim)
        k, v = self.wk(x), self.wv(x)
        if self.fp8:
            k, v = round_fp8(k, 128), round_fp8(v, 128)
        # Store index keys alongside MQA keys so batch and cache operations
        # always move both in the same order.
        k = mx.concatenate([k, self.indexer.keys(x)], axis=-1)[:, None]
        v = v[:, None]
        mask = create_attention_mask(x, cache)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
            # DSA needs both the index keys and random access to selected
            # positions, so unpack compressed caches before splitting keys.
            if not isinstance(k, mx.array):
                k, v = cache.dequantize_for_apc()
                k, v = k.astype(q.dtype), v.astype(q.dtype)
        k, index_k = mx.split(k, [self.dim], axis=-1)
        valid_keys = _key_validity(cache, padding_mask, b, n, k.shape[2])
        # Match the visible prefix and reduction order of single-token
        # decode even when a verification block crosses the sparse cutoff.
        if 1 < n <= 8:
            offset = k.shape[2] - n
            parts = []
            for i in range(n):
                end = offset + i + 1
                visible = (
                    mask[..., i : i + 1, :end] if isinstance(mask, mx.array) else None
                )
                parts.append(
                    self._attend(
                        x[:, i : i + 1],
                        q[:, i : i + 1],
                        k[:, :, :end],
                        v[:, :, :end],
                        index_k[:, :, :end],
                        visible,
                        valid_keys[:, :end] if valid_keys is not None else None,
                    )
                )
            y = mx.concatenate(parts, axis=1)
        else:
            y = self._attend(x, q, k, v, index_k, mask, valid_keys)
        y = y.reshape(b, n, -1)
        return self.wo(y)

    def _attend(self, x, q, k, v, index_k, mask, valid_keys):
        if k.shape[2] <= self.topk:
            if valid_keys is not None:
                if isinstance(mask, str):
                    mask = create_causal_mask(
                        q.shape[1], offset=k.shape[2] - q.shape[1]
                    )
                padding = valid_keys[:, None, None, :]
                mask = padding if mask is None else mask & padding
            # One tile needs no online merge. Use streaming SDPA across tiles.
            if q.shape[1] > 8 and k.shape[2] <= 64 and q.dtype == mx.bfloat16:
                return _single_tile_attention(q, k, v, mask)
            return mx.fast.scaled_dot_product_attention(
                q.swapaxes(1, 2), k, v, scale=self.dim**-0.5, mask=mask
            ).swapaxes(1, 2)

        # Bound temporary gathers to a small query tile even for long prompts.
        length = k.shape[2]
        offset = length - q.shape[1]
        parts = []
        for start in range(0, q.shape[1], 32):
            end = min(start + 32, q.shape[1])
            scores = self.indexer(x[:, start:end], index_k)
            if isinstance(mask, mx.array):
                visible = mask[:, 0, start:end] if mask.ndim == 4 else mask[start:end]
            else:
                visible = (
                    mx.arange(length)
                    <= mx.arange(offset + start, offset + end)[:, None]
                )
            if valid_keys is not None:
                visible = visible & valid_keys[:, None, :]
            scores = mx.where(visible, scores, -mx.inf)
            ids = mx.argpartition(-scores, self.topk - 1, axis=-1)[..., : self.topk]
            ids = mx.stop_gradient(ids)
            valid = mx.take_along_axis(scores, ids, axis=-1) != -mx.inf
            keys = mx.take_along_axis(k, ids[..., None], axis=2)
            values = mx.take_along_axis(v, ids[..., None], axis=2)
            parts.append(
                mx.fast.scaled_dot_product_attention(
                    q[:, start:end],
                    keys,
                    values,
                    scale=self.dim**-0.5,
                    mask=valid[:, :, None, :],
                )
            )
        return mx.concatenate(parts, axis=1)
