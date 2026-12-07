"""Native MLX Molmo3, including image-conditioned grounding feedback."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..base import InputEmbeddingsFeatures, LanguageModelOutput
from ..cache import KVCache
from .config import ModelConfig
from .grounding import (
    GroundingMixin,
    GroundingState,
    ImageContext,
    MaskAffinity,
    MlpMerge,
    SubpatchConv,
)
from .language import TextModel
from .vision import Connector, SinusoidalPosEmbed, VisionModel


@dataclass
class Molmo3InputEmbeddings(InputEmbeddingsFeatures):
    image_context: object = None
    padding_mask: object = None

    def to_dict(self):
        return {
            **super().to_dict(),
            "image_context": self.image_context,
            "padding_mask": self.padding_mask,
        }


def bidirectional_mask(input_ids, config, padding_mask=None):
    ids = np.array(input_ids)
    vision = np.isin(ids, config.vision_token_ids)
    spans = np.cumsum(~vision | (ids == config.frame_start_token_id), axis=-1)
    same_image = (
        vision[:, :, None]
        & vision[:, None, :]
        & (spans[:, :, None] == spans[:, None, :])
    )
    n = ids.shape[1]
    allowed = np.tri(n, dtype=bool)[None] | same_image
    if padding_mask is not None:
        allowed &= np.array(padding_mask, dtype=bool)[:, None, :]
    return mx.array(allowed[:, None])


class Molmo3Core(nn.Module, GroundingMixin):
    def __init__(self, config):
        super().__init__()
        self.config = config
        v, a, t = config.vision_config, config.adapter_config, config.text_config
        dim = v.hidden_size * len(a.vision_feature_layer)
        q, s, loc = config.point_query_dims
        sub, n_locs = config.subpatch_hidden_size, config.subpatch_location_size**2
        self.transformer = TextModel(t)
        self.vit = VisionModel(config)
        self.connector = Connector(config)
        self.subpatch_pos_embed = SinusoidalPosEmbed(
            dim, config.patch_position_embedding_size
        )
        self.x_norm = nn.RMSNorm(t.hidden_size, eps=t.rms_norm_eps)
        self.subpatch_hidden = nn.Linear(dim, sub)
        self.subpatch_conv = SubpatchConv(dim, sub, config.subpatch_conv_kernel)
        self.mask_affinity = MaskAffinity(dim, n_locs)
        self.patch_k = nn.Linear(t.hidden_size, q)
        self.subpatch_loc_k = MlpMerge(sub, t.hidden_size, sub * 2, s + loc * n_locs)
        self.patch_q = nn.Linear(t.hidden_size, q)
        self.subpatch_q = nn.Linear(t.hidden_size, s)
        self.loc_q = nn.Linear(t.hidden_size, n_locs)
        self.mask_q = nn.Linear(t.hidden_size, q + s + loc)
        self.build_subpatch_embeddings = nn.Linear(sub, t.hidden_size)
        self.build_location_embeddings = nn.Embedding(n_locs, t.hidden_size)

    def encode_images(self, input_ids, pixels, pooling, positions):
        b, crops, n, dim = pixels.shape
        grid = self.config.vision_config.grid_size
        x = pixels.reshape(b * crops, n, dim)
        if x.dtype == mx.uint8:
            x = x.astype(mx.float32) / 255.0 * 2 - 1
        hidden = self.vit(x.astype(self.vit.patch_embedding.weight.dtype))
        features = mx.concatenate(
            [hidden[i] for i in self.config.adapter_config.vision_feature_layer], -1
        ).reshape(b, crops * n, -1)
        features = features + self.subpatch_pos_embed(
            mx.maximum(positions.reshape(b, crops * n, 3), 0)
        ).astype(features.dtype)
        weights = self.mask_affinity(features, grid)
        valid = pooling >= 0
        batch = mx.arange(b)[:, None, None]
        indices = mx.maximum(pooling, 0)
        conv = self.subpatch_conv(features, grid)[batch, indices] * valid[..., None]
        vit = features[batch, indices] * valid[..., None]
        rows = tuple(mx.array(x) for x in np.nonzero(np.array(valid.any(-1))))
        image_features = self.connector(vit[rows], valid[rows])
        return ImageContext(pooling, image_features, vit, conv, weights, input_ids)


class Model(nn.Module):
    # All tokens in an image span must be available to its first query.
    no_chunked_prefill = True
    # Cache replacement drops the per-request grounding feedback.
    supports_kv_quantization = False

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = Molmo3Core(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def language_model(self):
        return self

    @property
    def layers(self):
        return self.model.transformer.blocks

    def make_cache(self):
        return [KVCache() for _ in self.layers]

    @staticmethod
    def grounding(cache):
        state = getattr(cache[0], "_molmo3_grounding", None)
        return state.results if state is not None else []

    def get_input_embeddings(self, input_ids, pixel_values=None, mask=None, **kwargs):
        c = self.config
        ids = input_ids.astype(mx.int32)
        x = self.model.transformer.wte(
            mx.where(ids == c.image_low_res_id, c.image_patch_id, ids)
        )
        context = None
        if pixel_values is not None:
            pooling, positions = kwargs.get("token_pooling"), kwargs.get(
                "patch_pos_ids"
            )
            if pooling is None or positions is None:
                raise ValueError(
                    "Molmo3 images require token_pooling and patch_pos_ids"
                )
            context = self.model.encode_images(ids, pixel_values, pooling, positions)
            rows = tuple(
                mx.array(x)
                for x in np.nonzero(
                    np.array((ids == c.image_patch_id) | (ids == c.image_low_res_id))
                )
            )
            if len(rows[0]) != len(context.image_features):
                raise ValueError("Image token and feature counts do not match")
            x[rows] = context.image_features.astype(x.dtype)
        has_points = np.isin(np.array(ids), c.grounding_token_ids).any()
        if has_points:
            if context is None:
                raise ValueError("Grounding in the prompt requires images or video")
            x = self.model.add_input_point_feedback(
                x, ids, kwargs.get("input_point_ids"), context
            )
        padding = (
            mask
            if mask is not None and mask.ndim == 2
            else mx.ones(ids.shape, dtype=mx.int32)
        )
        positions = mx.maximum(mx.cumsum(padding, -1) - 1, 0)
        return Molmo3InputEmbeddings(
            inputs_embeds=x,
            attention_mask_4d=bidirectional_mask(ids, c, padding),
            position_ids=positions,
            image_context=context,
            padding_mask=padding,
        )

    def __call__(
        self,
        input_ids=None,
        pixel_values=None,
        mask=None,
        cache=None,
        inputs_embeds=None,
        attention_mask_4d=None,
        position_ids=None,
        image_context=None,
        padding_mask=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if input_ids is None:
            input_ids = kwargs.pop("inputs", None)
        offset = cache[0].offset if cache else 0
        if isinstance(offset, mx.array):
            raise ValueError(
                "Molmo3 grounding requires an individual request cache; continuous batching is not supported"
            )
        if offset and inputs_embeds is not None:
            raise ValueError(
                "Molmo3 prefix-cache reuse is not supported; start a fresh prompt cache"
            )
        state = getattr(cache[0], "_molmo3_grounding", None) if cache else None
        if offset == 0 and inputs_embeds is None:
            embeddings = self.get_input_embeddings(
                input_ids, pixel_values, mask=mask, **kwargs
            )
            inputs_embeds = embeddings.inputs_embeds
            attention_mask_4d = embeddings.attention_mask_4d
            position_ids = embeddings.position_ids
            image_context = embeddings.image_context
            padding_mask = embeddings.padding_mask
        elif inputs_embeds is None:
            ids = mx.where(
                input_ids == self.config.image_low_res_id,
                self.config.image_patch_id,
                input_ids,
            )
            inputs_embeds = self.model.transformer.wte(ids)
            if state is not None:
                if input_ids.shape[1] != 1:
                    raise ValueError("Grounded decoding requires one token per step")
                inputs_embeds = self.model.add_grounding_feedback(inputs_embeds, state)
        if offset == 0 and cache:
            cache[0]._molmo3_grounding = None
            cache[0]._molmo3_padding = padding_mask
            state = None
        b, n, _ = inputs_embeds.shape
        if position_ids is None:
            padding = getattr(cache[0], "_molmo3_padding", None) if cache else None
            pad_count = (padding == 0).sum(-1)[:, None] if padding is not None else 0
            position_ids = (
                mx.broadcast_to(mx.arange(offset, offset + n)[None], (b, n)) - pad_count
            )
        if attention_mask_4d is None and n > 1:
            attention_mask_4d = (
                mx.arange(offset + n)[None, :] <= mx.arange(offset, offset + n)[:, None]
            )
        if offset and cache and getattr(cache[0], "_molmo3_padding", None) is not None:
            padding = cache[0]._molmo3_padding
            keys = mx.concatenate(
                [
                    padding.astype(mx.bool_),
                    mx.ones((b, offset + n - padding.shape[1]), dtype=mx.bool_),
                ],
                -1,
            )[:, None, None]
            attention_mask_4d = (
                keys if attention_mask_4d is None else attention_mask_4d & keys
            )
        hidden = self.model.transformer(
            inputs_embeds, position_ids, attention_mask_4d, cache
        )
        if image_context is not None:
            if offset:
                raise ValueError("Start a fresh prompt cache when supplying images")
            state = GroundingState(b)
            state.image = self.model.build_image_cache(hidden, image_context)
            if cache:
                cache[0]._molmo3_grounding = state
        keep = hidden[:, -logits_to_keep:] if logits_to_keep else hidden
        logits = self.lm_head(self.model.transformer.ln_f(keep))
        if state is not None:
            logits = self.model.resolve_grounding(
                input_ids[:, -1], hidden[:, -1], logits, state
            )
        return LanguageModelOutput(logits=logits)

    @staticmethod
    def sanitize(weights):
        result = {}
        for name, value in weights.items():
            name = name.replace(
                "model.vit.transformer.resblocks.", "model.vit.resblocks."
            )
            # Source Conv2d uses OIHW; MLX uses OHWI. The shapes distinguish
            # original and already-converted weights, so reload is idempotent.
            if (
                name
                in (
                    "model.subpatch_conv.proj.weight",
                    "model.subpatch_conv.conv.weight",
                    "model.mask_affinity.conv.weight",
                )
                and value.ndim == 4
                and value.shape[2] == value.shape[3]
            ):
                value = value.transpose(0, 2, 3, 1)
            result[name] = value
        return result

    @staticmethod
    def quant_predicate(path, module):
        # Preserve the vision encoder, spatial heads, and special-token embeddings.
        return path.startswith("model.transformer.blocks.") or path == "lm_head"
