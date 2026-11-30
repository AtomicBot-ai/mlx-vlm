from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..base import InputEmbeddingsFeatures
from .config import ModelConfig
from .language import LanguageModel
from .vision import VisionModel


def _expand_routed_prompt(
    input_ids,
    mask,
    image_token_id,
    coarse_tokens_per_tile,
    tile_routes,
    limit,
    trim_order,
):
    """Expand each tile and apply the processor's truncation order to IDs and mask."""
    ids = np.asarray(input_ids)
    image_positions = np.flatnonzero(ids[0] == image_token_id)
    if len(image_positions) != len(tile_routes) * coarse_tokens_per_tile:
        raise ValueError("The prompt must contain all image tokens before routing.")
    repeats = np.ones(ids.shape[1], dtype=int)
    repeats[image_positions] = np.repeat(
        np.where(tile_routes, 4, 1), coarse_tokens_per_tile
    )
    if limit is not None:
        excess = max(0, int(repeats.sum()) - int(limit))
        trim = np.asarray(trim_order)[:excess]
        if np.any(ids[0, trim] == image_token_id):
            raise ValueError(
                "Truncation would remove routed image tokens. Increase max_length."
            )
        repeats[trim] = 0
    indices = np.repeat(np.arange(ids.shape[1]), repeats)
    indices = mx.array(indices, dtype=mx.uint32)
    return input_ids[:, indices], mask[:, indices] if mask is not None else None


class DensityRouter(nn.Module):
    """Predicts from the vision features of a sample's tiles if it needs the fine path."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden_size = config.vision_config.hidden_size
        self.att = nn.Linear(hidden_size, 1)
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, config.density_router_hidden_size)
        self.fc2 = nn.Linear(config.density_router_hidden_size, 1)

    def __call__(self, hidden_states: mx.array, tiles_per_sample: list) -> mx.array:
        # Attention-pool the patches of every tile, then average the tiles of every sample.
        weights = mx.softmax(self.att(hidden_states), axis=1)
        tile_features = (hidden_states * weights).sum(axis=1)
        offsets = np.cumsum([0] + list(tiles_per_sample))
        sample_features = mx.stack(
            [
                tile_features[int(s) : int(e)].mean(axis=0)
                for s, e in zip(offsets[:-1], offsets[1:])
            ]
        )
        hidden = nn.gelu(self.fc1(self.norm(sample_features)))
        return self.fc2(hidden).squeeze(-1)


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.vision_model = VisionModel(config.vision_config)
        self.language_model = LanguageModel(config.text_config)
        if config.density_router_hidden_size is not None:
            self.density_router = DensityRouter(config)

    @staticmethod
    def _real_tiles(pixel_values: mx.array, pixel_attention_mask: Optional[mx.array]):
        """Flatten (batch, tiles, C, H, W) to the real tiles, channels last."""
        if pixel_values.ndim == 4:
            pixel_values = pixel_values[None]
        batch_size, num_tiles = pixel_values.shape[:2]
        if pixel_attention_mask is None:
            tile_mask = np.ones((batch_size, num_tiles), dtype=bool)
        else:
            tile_mask = np.array(pixel_attention_mask).astype(bool)
            if tile_mask.ndim > 2:
                # Per-pixel masks: a tile is real if any of its pixels is.
                tile_mask = tile_mask.reshape(batch_size, num_tiles, -1).any(-1)
        flat = pixel_values.reshape(batch_size * num_tiles, *pixel_values.shape[2:])
        tiles = flat[mx.array(np.flatnonzero(tile_mask), dtype=mx.uint32)]
        return tiles.transpose(0, 2, 3, 1), tile_mask.sum(-1).tolist()

    def encode_images(self, pixel_values: mx.array, **kwargs) -> list:
        """Image tokens, stacked DeepStack features and route, for the vision cache."""
        tiles, tiles_per_sample = self._real_tiles(
            pixel_values, kwargs.get("pixel_attention_mask")
        )
        fine = kwargs.get("tile_fine_mask") is not None
        if kwargs.get("auto_fine_route") is None:
            features, deepstack = self.vision_model(tiles, fine=fine)
            return [features, mx.stack(deepstack, axis=1), mx.array(fine)]

        if fine:
            raise ValueError("Pass either tile_fine_mask or auto_fine_route.")
        if len(tiles_per_sample) != 1:
            raise ValueError('fine_route="auto" takes one sample at a time.')
        if "density_router" not in self:
            raise ValueError("This checkpoint has no density router.")
        page_sizes = kwargs.get("image_tiles_per_page")
        page_sizes = (
            tiles_per_sample if page_sizes is None else np.asarray(page_sizes).tolist()
        )
        if not page_sizes or min(page_sizes) < 1 or sum(page_sizes) != tiles.shape[0]:
            raise ValueError(
                "Page tile counts must account for every valid image tile."
            )

        hidden, taps = self.vision_model.encode(
            tiles.astype(self.vision_model.embeddings.patch_embedding.weight.dtype)
        )
        page_routes = self._route(hidden, page_sizes).tolist()
        features, deepstack = [], []
        start = 0
        for count, fine in zip(page_sizes, page_routes):
            end = start + count
            page, page_taps = self.vision_model.connector(
                hidden[start:end], [tap[start:end] for tap in taps], fine=fine
            )
            features.append(page)
            deepstack.append(mx.stack(page_taps, axis=1))
            start = end
        # The prompt has one coarse block per valid tile, in this same order.
        tile_routes = mx.array(np.repeat(page_routes, page_sizes))
        return [mx.concatenate(features), mx.concatenate(deepstack), tile_routes]

    def resolve_generation_inputs(self, input_ids, pixel_values, mask, kwargs: dict):
        """Resolve fine_route="auto" before the prompt is processed.

        The density router chooses the connector path from the vision encoder
        output, which is computed once and kept as cached_image_features. A page
        on the fine path gets four image tokens for each image token of the prompt.
        Returns the prompt token ids and the attention mask; updates kwargs.
        """
        if kwargs.get("auto_fine_route") is None or pixel_values is None:
            return input_ids, mask
        if mask is None:
            mask = kwargs.pop("attention_mask", None)
        cached = kwargs.get("cached_image_features")
        # Fixed-route cache entries contain a scalar flag, with no router decisions.
        if cached is None or cached[2].ndim == 0:
            cached = self.encode_images(pixel_values, **kwargs)
            mx.eval(cached)
            kwargs["cached_image_features"] = cached
        del kwargs["auto_fine_route"]
        limit = kwargs.pop("route_max_length", None)
        trim_order = kwargs.pop("route_trim_order", None)
        tile_routes = np.asarray(cached[2]).reshape(-1)
        if not tile_routes.any():
            return input_ids, mask
        kwargs["tile_fine_mask"] = cached[2]
        return _expand_routed_prompt(
            input_ids,
            mask,
            self.config.image_token_id,
            self.vision_model.connector.coarse.grid_size**2,
            tile_routes,
            limit,
            trim_order,
        )

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ):
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        if pixel_values is None:
            return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

        if kwargs.get("auto_fine_route") is not None:
            raise ValueError(
                'fine_route="auto" changes the number of image tokens in the prompt; '
                "generate and stream_generate resolve it. Elsewhere, choose the path "
                "with predict_fine_route and pass fine_route=True for the fine path."
            )
        fine = kwargs.get("tile_fine_mask") is not None
        vision_cache, image_key = kwargs.get("vision_cache"), kwargs.get("_image_key")
        cached = kwargs.get("cached_image_features")
        if cached is None and vision_cache is not None and image_key is not None:
            cached = vision_cache.get(image_key)
        # Use a cached entry only when it has the requested route.
        if cached is not None:
            routes = cached[2]
            if routes.ndim == 0:  # Fixed-route entry (one path for the whole batch).
                matches_route = bool(routes.item()) == fine
            elif fine:
                matches_route = mx.array_equal(routes, kwargs["tile_fine_mask"]).item()
            else:
                matches_route = not mx.any(routes).item()
            if not matches_route:
                cached = None
        if cached is None:
            cached = self.encode_images(pixel_values, **kwargs)
            if vision_cache is not None and image_key is not None:
                mx.eval(cached)
                vision_cache.put(image_key, cached)
        image_features, stacked = cached[0], cached[1]

        image_mask = input_ids == self.config.image_token_id
        mask_np = np.array(image_mask)
        n_image_tokens = int(mask_np.sum())
        if n_image_tokens != image_features.shape[0]:
            raise ValueError(
                "Image features and image tokens do not match: "
                f"tokens: {n_image_tokens}, features {image_features.shape[0]}"
            )
        positions = mx.array(np.flatnonzero(mask_np), dtype=mx.uint32)
        B, L, D = inputs_embeds.shape
        flat = inputs_embeds.reshape(B * L, D)
        flat[positions] = image_features.astype(flat.dtype)
        inputs_embeds = flat.reshape(B, L, D)

        # Dense (batch, length, layers, hidden) with zeros at text positions, so
        # batched prefill pads and slices it like inputs_embeds.
        stacked = stacked.astype(inputs_embeds.dtype)
        deepstack = mx.zeros((B * L, *stacked.shape[1:]), dtype=stacked.dtype)
        deepstack[positions] = stacked
        deepstack_visual_embeds = deepstack.reshape(B, L, *stacked.shape[1:])
        if not self.training:
            mx.eval(deepstack_visual_embeds)
        return InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )

    def predict_fine_route(
        self, pixel_values: mx.array, pixel_attention_mask: Optional[mx.array] = None
    ) -> mx.array:
        """True for the samples that need the fine connector path.

        Route them by calling the processor again with fine_route=True.
        """
        tiles, tiles_per_sample = self._real_tiles(pixel_values, pixel_attention_mask)
        hidden_states, _ = self.vision_model.encode(
            tiles.astype(self.vision_model.embeddings.patch_embedding.weight.dtype)
        )
        return self._route(hidden_states, tiles_per_sample)

    def _route(self, hidden_states: mx.array, tiles_per_sample: list) -> mx.array:
        if "density_router" not in self:
            raise ValueError("This checkpoint has no density router.")
        logits = self.density_router(hidden_states, tiles_per_sample)
        return mx.sigmoid(logits) >= self.config.density_router_threshold

    @property
    def layers(self):
        return self.language_model.model.layers

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        **kwargs,
    ):
        features = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        return self.language_model(
            input_ids,
            inputs_embeds=features.inputs_embeds,
            mask=mask,
            cache=cache,
            deepstack_visual_embeds=features.deepstack_visual_embeds,
            logits_to_keep=kwargs.get("logits_to_keep", 0),
        )

    def sanitize(self, weights):
        prefixes = (
            ("model.text_model.", "language_model.model."),
            ("model.vision_model.", "vision_model."),
            ("model.density_router.", "density_router."),
            ("lm_head.", "language_model.lm_head."),
        )
        sanitized = {}
        for k, v in weights.items():
            # The MTP heads load as a drafter (speculative/drafters/granite_docling_mtp).
            if k.startswith("mtp."):
                continue
            for source, target in prefixes:
                if k.startswith(source):
                    k = target + k[len(source) :]
                    break
            if (
                k.startswith("language_model.lm_head.")
                and self.config.text_config.tie_word_embeddings
            ):
                continue
            sanitized[k] = v
        return sanitized
