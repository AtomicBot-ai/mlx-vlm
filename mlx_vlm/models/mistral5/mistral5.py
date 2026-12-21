import mlx.core as mx
import mlx.nn as nn

from ..base import InputEmbeddingsFeatures
from ..pixtral import VisionModel
from .config import ModelConfig
from .language import LanguageModel
from .weights import sanitize_consolidated


class PatchMerger(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.vision_config.hidden_size
        self.patch = config.vision_config.patch_size
        self.merge = config.spatial_merge_size
        self.merging_layer = nn.Linear(d * self.merge**2, d, bias=False)

    def __call__(self, features, image_sizes):
        s = self.merge
        d = features.shape[-1]
        parts = []
        start = 0
        for height, width in image_sizes:
            h, w = height // self.patch, width // self.patch
            grid = features[0, start : start + h * w].reshape(h // s, s, w // s, s, d)
            parts.append(grid.transpose(0, 2, 4, 1, 3).reshape(-1, d * s * s))
            start += h * w
        return self.merging_layer(mx.concatenate(parts))


class Adapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.text_config.hidden_size
        self.w_in = nn.Linear(config.vision_config.hidden_size, d, bias=False)
        self.w_out = nn.Linear(d, d, bias=False)

    def __call__(self, x):
        return self.w_out(nn.gelu_approx(self.w_in(x)))


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config.text_config)
        self.vision_tower = VisionModel(config.vision_config)
        self.pre_mm_projector_norm = nn.RMSNorm(
            config.vision_config.hidden_size, eps=config.vision_config.rms_norm_eps
        )
        self.patch_merger = PatchMerger(config)
        self.vision_language_adapter = Adapter(config)

    def encode_image(self, pixel_values, image_sizes=None, **kwargs):
        if pixel_values.ndim == 3:
            pixel_values = pixel_values[None]
        if image_sizes is None:
            image_sizes = [pixel_values.shape[-2:]] * pixel_values.shape[0]
        elif isinstance(image_sizes, mx.array):
            image_sizes = image_sizes.tolist()
        features, _ = self.vision_tower(
            pixel_values.transpose(0, 2, 3, 1), image_sizes=image_sizes
        )
        merged = self.patch_merger(self.pre_mm_projector_norm(features), image_sizes)
        return self.vision_language_adapter(merged)

    def get_input_embeddings(self, input_ids, pixel_values=None, **kwargs):
        embeds = self.language_model.model.embed_tokens(input_ids)
        features = kwargs.get("cached_image_features")
        if features is None and pixel_values is not None:
            features = self.encode_image(pixel_values, **kwargs)
        if features is not None:
            mask = input_ids == self.config.image_token_id
            features = features.reshape(-1, embeds.shape[-1])
            if mask.sum().item() != features.shape[0]:
                raise ValueError(
                    "Mistral 5 image token count does not match image features"
                )
            idx = mx.maximum(mx.cumsum(mask.flatten().astype(mx.int32)) - 1, 0).reshape(
                mask.shape
            )
            embeds = mx.where(mask[..., None], features[idx], embeds)
        return InputEmbeddingsFeatures(inputs_embeds=embeds)

    def __call__(self, input_ids, pixel_values=None, mask=None, cache=None, **kwargs):
        embeds = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        return self.language_model(
            input_ids,
            cache=cache,
            inputs_embeds=embeds.inputs_embeds,
            mask=mask,
            **kwargs,
        )

    def sanitize(self, weights):
        return sanitize_consolidated(weights, self.config)
