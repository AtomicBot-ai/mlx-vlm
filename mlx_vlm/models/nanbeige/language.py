"""Nanbeige's shared-weight decoder passes using the common Llama blocks."""

import mlx.core as mx
import mlx.nn as nn

from ..base import create_attention_mask
from ..cache import KVCache, RotatingKVCache
from ..llama.language import LanguageModel as LlamaLanguageModel
from ..llama.language import LlamaModel


class _LayerCaches(list):
    """Keep prompt padding when KV quantization replaces individual entries."""

    key_validity = None


def _attention_mask(h, caches, padding_mask):
    """Combine causal attention with padded keys, including earlier chunks."""
    batch, length = h.shape[:2]
    cache = caches[0]
    # Also accept ordinary lists of caller-supplied or rotating caches.
    owner = caches if isinstance(caches, _LayerCaches) else cache
    previous = getattr(owner, "key_validity", None)
    if padding_mask is None and previous is None:
        return create_attention_mask(h, cache)

    if padding_mask is None:
        valid = mx.ones((batch, length), mx.bool_)
    else:
        if (
            padding_mask.ndim != 2
            or padding_mask.shape[0] not in (1, batch)
            or padding_mask.shape[1] < length
        ):
            raise ValueError(
                "Expected a (batch, tokens) padding mask covering the input"
            )
        valid = mx.broadcast_to(
            padding_mask[:, -length:].astype(mx.bool_), (batch, length)
        )

    causal = create_attention_mask(h, cache, return_array=True)
    if hasattr(cache, "left_padding"):
        # Batch caches track the prefix as rows are filtered and extended.
        prefix = causal.shape[-1] - length
        valid = mx.pad(valid, [(0, 0), (prefix, 0)], constant_values=True)
    elif isinstance(cache, RotatingKVCache):
        # Mirror the key layout, including retained prefix slots and ring writes.
        if previous is None and cache.keys is not None:
            previous = mx.ones((batch, 1, cache.keys.shape[2], 1), mx.bool_)
        ring = RotatingKVCache.from_state((previous, previous), cache.meta_state)
        current = valid[:, None, :, None]
        keys, _ = ring.update_and_fetch(current, current)
        owner.key_validity = ring.keys
        valid = keys[:, 0, :, 0]
    elif cache is not None:
        if cache.offset:
            prefix = (
                previous[:, : cache.offset]
                if previous is not None
                else mx.ones((batch, cache.offset), mx.bool_)
            )
            valid = mx.concatenate([prefix, valid], axis=1)
        owner.key_validity = valid

    keys = valid[:, None, None, :]
    return keys if causal is None else causal & keys


class NanbeigeModel(LlamaModel):
    def __call__(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        capture_layer_ids=None,
        hidden_sink=None,
        padding_mask=None,
    ):
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        count = len(self.layers) * self.args.num_loops
        if cache is None:
            cache = [None] * count
        elif len(cache) != count:
            raise ValueError(
                f"Nanbeige requires {count} cache entries, got {len(cache)}"
            )

        capture = set(capture_layer_ids or [])
        # All visits advance together, so their key validity and causal masks agree.
        mask = _attention_mask(h, cache, padding_mask)
        for loop in range(self.args.num_loops):
            start = loop * len(self.layers)
            for index, layer in enumerate(self.layers, start):
                h = layer(h, mask, cache[index])
                if index in capture:
                    hidden_sink.append(h)
            if not self.args.skip_loop_final_norm:
                h = self.norm(h)

        return self.norm(h) if self.args.skip_loop_final_norm else h


class LanguageModel(LlamaLanguageModel):
    uses_token_padding_mask = True
    supports_rotating_kv_cache = True

    def __init__(self, args):
        nn.Module.__init__(self)
        self.args = self.config = args
        self.model_type = args.model_type
        self.model = NanbeigeModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    @property
    def layers(self):
        # Expose execution order without registering duplicate parameters.
        return self.model.layers * self.args.num_loops

    def make_cache(self):
        # Each visit needs its own history even though layer weights are shared.
        return _LayerCaches(KVCache() for _ in self.layers)
