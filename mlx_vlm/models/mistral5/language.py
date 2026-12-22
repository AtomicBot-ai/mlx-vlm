import mlx.core as mx
import mlx.nn as nn

from ..base import LanguageModelOutput
from ..cache import ArraysCache, KVCache
from ..switch_layers import QuantizedSwitchLinear, SwitchMLP, _gather_sort
from .attention import GatedDeltaProduct, Linear, SparseAttention
from .config import TextConfig, expert_partitions
from .expert_reduce import reduce_experts
from .mxfp4 import ExpertLinear
from .output import OutputProjection


class RMSNorm(nn.RMSNorm):
    """Keep the normalized value in FP32 through the learned scale."""

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight.astype(mx.float32), self.eps).astype(
            x.dtype
        )


def _clamped_relu(x, limit):
    return nn.relu(limit * mx.tanh(x.astype(mx.float32) / limit))


@mx.compile
def _routed_activation(x, limit):
    return mx.square(_clamped_relu(x, limit).astype(x.dtype))


@mx.compile
def clamped_relu2(x, limit):
    return mx.square(_clamped_relu(x, limit)).astype(x.dtype)


class FeedForward(nn.Module):
    def __init__(self, config, intermediate):
        super().__init__()
        self.limit = config.squared_relu_tanh_clamp_scale
        self.w1 = Linear(config.hidden_size, intermediate, bias=False)
        self.w2 = Linear(intermediate, config.hidden_size, bias=False)

    def __call__(self, x):
        return self.w2(clamped_relu2(self.w1(x), self.limit))


class PartitionedDown(ExpertLinear):
    """Project independent slices of the intermediate dimension in one gather."""

    def __init__(self, h, d, parts, num_experts, **kwargs):
        super().__init__(h // parts, d, parts * num_experts, **kwargs)
        self.parts = parts
        self.count = num_experts

    def partials(self, x, indices, sorted_indices=False):
        x = mx.moveaxis(x.reshape(*x.shape[:-1], self.parts, -1), -2, 0)
        offsets = mx.arange(self.parts, dtype=indices.dtype) * self.count
        ids = indices + offsets.reshape(self.parts, *([1] * indices.ndim))
        return super().__call__(x, ids, sorted_indices)

    def __call__(self, x, indices, sorted_indices=False):
        y = self.partials(x, indices, sorted_indices)
        return y.astype(mx.float32).sum(0).astype(y.dtype)


class PackedExperts(SwitchMLP):
    """Keep activations in the model dtype through both MXFP4 projections."""

    def __init__(self, config):
        nn.Module.__init__(self)
        moe = config.moe
        d, h = moe["expert_latent_dim"], moe["expert_hidden_dim"]
        args = dict(
            num_experts=moe["num_experts"],
            bias=False,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        self.parts = expert_partitions(moe)
        self.fc1 = ExpertLinear(d, h, **args)
        self.fc2 = (
            PartitionedDown(h, d, self.parts, **args)
            if self.parts > 1
            else QuantizedSwitchLinear(h, d, **args)
        )
        self.limit = config.squared_relu_tanh_clamp_scale

    def activation(self, x):
        # The routed kernel rounds the clamp before squaring. Dense and
        # shared FFNs keep the intermediate in FP32 through the square.
        return _routed_activation(x, self.limit)

    def weighted(self, x, indices, weights):
        x = mx.expand_dims(x, (-2, -3))
        order = None
        if indices.size >= 64 and x.shape[1] > 8:
            x, indices, order = _gather_sort(x, indices)
        if self.training:
            indices = mx.stop_gradient(indices)
        hidden = self.fc1(x, indices, sorted_indices=order is not None)
        hidden = self.activation(hidden)
        if self.parts == 1:
            y = self.fc2(hidden, indices, sorted_indices=order is not None)
            if order is not None:
                y = y[order]
            y = y.reshape(*weights.shape, -1)
            return (y * weights[..., None]).sum(axis=-2).astype(y.dtype)

        out = self.fc2.partials(hidden, indices, sorted_indices=order is not None)
        return reduce_experts(out, weights, order)


class ShortcutMoE(nn.Module):
    def __init__(self, config, use_shortcut=True):
        super().__init__()
        moe = config.moe
        d, latent = config.hidden_size, moe["expert_latent_dim"]
        self.topk = moe["num_experts_per_tok"]
        self.scale = moe["routed_scale"]
        self.logit_bias = moe["router_bias_space"] == "logit"
        self.gate = Linear(d, moe["num_experts"], bias=False)
        self.router_biases = mx.zeros((moe["num_experts"],))
        self.routed_expert_down_proj = Linear(d, latent, bias=False)
        self.routed_expert_norm = RMSNorm(latent, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = Linear(latent, d, bias=False)
        self.experts = PackedExperts(config)
        self.shared_experts = FeedForward(config, moe["expert_hidden_dim"])
        self.shortcut_moe_pre_norm = (
            RMSNorm(d, eps=config.rms_norm_eps) if use_shortcut else nn.Identity()
        )

    def route(self, x):
        logits = self.gate(x.astype(mx.float32))
        scores = mx.sigmoid(logits)
        # Bias only affects expert selection, never the mixing coefficients.
        keys = (logits if self.logit_bias else scores) + self.router_biases
        indices = mx.argpartition(-keys, self.topk - 1, axis=-1)[..., : self.topk]
        indices = mx.stop_gradient(indices)
        weights = mx.take_along_axis(scores, indices, axis=-1)
        return indices, weights / weights.sum(axis=-1, keepdims=True) * self.scale

    def __call__(self, x, shortcut):
        shortcut = self.shortcut_moe_pre_norm(shortcut)
        indices, weights = self.route(shortcut)
        y = self.experts.weighted(
            self.routed_expert_down_proj(shortcut), indices, weights
        )
        y = self.routed_expert_up_proj(self.routed_expert_norm(y))
        return y.astype(mx.float32) + self.shared_experts(x)


@mx.compile
def _read_streams(streams, logits):
    # The read coefficients are rounded to the stream dtype before the
    # FP32 dot product. Fuse the small reduction into the elementwise work.
    w = mx.sigmoid(logits.astype(mx.float32)).astype(streams.dtype).astype(mx.float32)
    mixed = streams[..., 0, :] * w[0]
    for i in range(1, w.shape[0]):
        mixed = mixed + streams[..., i, :] * w[i]
    return mixed.astype(streams.dtype)


@mx.compile
def _write_streams(streams, update, retention, write_logit, max_forget):
    keep = 1 - max_forget * mx.sigmoid(-retention.astype(mx.float32))
    write = 2 * mx.sigmoid(write_logit.astype(mx.float32))
    return (streams * keep[:, None] + update[..., None, :] * write[:, None]).astype(
        streams.dtype
    )


class WideRead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.read_logit = mx.zeros((config.num_residuals,))

    def __call__(self, streams):
        return _read_streams(streams, self.read_logit)


class Connection(WideRead):
    def __init__(self, config):
        super().__init__(config)
        self.max_forget = config.max_forget
        self.write_logit = mx.zeros((config.num_residuals,))
        self.retention_logit = mx.zeros((config.num_residuals,))

    def write(self, streams, update):
        return _write_streams(
            streams, update, self.retention_logit, self.write_logit, self.max_forget
        )


class DecoderLayer(nn.Module):
    def __init__(self, config, mixer, ffn):
        super().__init__()
        self.is_linear = mixer == "M"
        self.attention = (
            GatedDeltaProduct(config) if self.is_linear else SparseAttention(config)
        )
        self.attention_connection = Connection(config)
        self.attention_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = None
        if ffn:
            self.ffn_connection = Connection(config)
            self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if ffn == "E":
                self.shortcut_moe_reader = WideRead(config)
                self.ffn = ShortcutMoE(config)
            else:
                self.ffn = FeedForward(config, config.intermediate_size)

    def __call__(self, streams, cache, gdn_states=None, padding_mask=None):
        # The routed path reads the pre-mixer streams. The shared path
        # consumes the post-mixer read, with its own normalization.
        x = self.attention_norm(self.attention_connection(streams))
        if self.is_linear and gdn_states is not None:
            # Keep the pre-verify recurrence and normalized mixer inputs. On a
            # rejection we replay only GDP, never the MLP or the attention KV.
            gdn_states.append((cache[0], cache[1], x))
        y = self.attention_connection.write(
            streams, self.attention(x, cache, padding_mask=padding_mask)
        )
        if self.ffn is None:
            return y
        x = self.ffn_norm(self.ffn_connection(y))
        if isinstance(self.ffn, ShortcutMoE):
            update = self.ffn(x, self.shortcut_moe_reader(streams))
        else:
            update = self.ffn(x)
        return self.ffn_connection.write(y, update)


class Mistral5Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            DecoderLayer(config, mixer, ffn) for _, mixer, ffn in config.blocks
        ]
        self.num_residuals = config.num_residuals
        self.wide_residual_readout = WideRead(config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self, inputs, cache, inputs_embeds, gdn_states=None, padding_mask=None
    ):
        x = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        if padding_mask is not None:
            b, n = x.shape[:2]
            if (
                padding_mask.ndim != 2
                or padding_mask.shape[0] not in (1, b)
                or padding_mask.shape[1] < n
            ):
                raise ValueError("Expected a (batch, tokens) mask covering the input")
            padding_mask = mx.broadcast_to(
                padding_mask.astype(mx.bool_), (b, padding_mask.shape[1])
            )
        streams = mx.broadcast_to(
            x[..., None, :], (*x.shape[:2], self.num_residuals, x.shape[-1])
        )
        if cache is None:
            cache = [None] * len(self.layers)
        for layer, entry in zip(self.layers, cache, strict=True):
            streams = layer(streams, entry, gdn_states, padding_mask)
        return self.norm(self.wide_residual_readout(streams))


class LanguageModel(nn.Module):
    supports_logits_to_keep = True
    uses_token_padding_mask = True

    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.model = Mistral5Model(config)
        self.lm_head = OutputProjection(
            config.hidden_size, config.vocab_size, bias=False
        )

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            ArraysCache(2) if layer.is_linear else KVCache() for layer in self.layers
        ]

    def chunked_prefill_policy(
        self, *, draft_model=None, draft_kind=None, prefill_kwargs=None, **kwargs
    ):
        # MTP can seed from the final prompt chunk. Match normal decoding's
        # chunk boundaries so the target uses the same BF16 reductions.
        return draft_model is None or (
            draft_kind == "mtp" and bool((prefill_kwargs or {}).get("return_hidden"))
        )

    def __call__(
        self,
        inputs=None,
        cache=None,
        inputs_embeds=None,
        return_hidden=False,
        return_shared_kv=False,
        skip_logits=False,
        logits_to_keep=0,
        mask=None,
        attention_mask=None,
        **kwargs,
    ):
        if inputs is None:
            inputs = kwargs.get("input_ids")
        h = self.model(
            inputs,
            cache,
            inputs_embeds,
            padding_mask=mask if mask is not None else attention_mask,
        )
        return LanguageModelOutput(
            logits=(
                None
                if skip_logits
                else self.speculative_logits_from_hidden(h[:, -logits_to_keep:])
            ),
            hidden_states=[h] if return_hidden else None,
            shared_kv_states={} if return_shared_kv else None,
        )

    def speculative_logits_from_hidden(self, hidden):
        return self.lm_head(hidden).astype(mx.float32)

    def speculative_argmax_from_hidden(self, hidden):
        return mx.argmax(self.speculative_logits_from_hidden(hidden), axis=-1)

    def speculative_verify_hidden(self, inputs, cache):
        states = []
        hidden = self.model(inputs, cache, None, gdn_states=states)
        return hidden, {}, states

    def rollback_speculative_cache(self, caches, gdn_states, accepted, block_size):
        if isinstance(accepted, mx.array):
            accepted = accepted.reshape(-1).tolist()
        counts = [accepted] if isinstance(accepted, int) else list(accepted)
        keep = [count + 1 for count in counts]
        width = max(keep)
        padding = [width - n for n in keep]
        states = iter(gdn_states)
        for layer, cache in zip(self.layers, caches, strict=True):
            if layer.is_linear:
                history, state, x = next(states)
                cache[0], cache[1] = history, state
                cache.finalize()
                if any(padding):
                    cache.prepare(lengths=keep)
                layer.attention(x[:, :width], cache)
                cache.finalize()
            else:
                cache.trim(block_size - width)
                if any(padding):
                    cache.prepare(right_padding=padding)
                    cache.finalize()
        return width - 1
