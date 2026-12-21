from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ..base import InputEmbeddingsFeatures, masked_scatter_mlx
from .config import ModelConfig
from .language import LanguageModel, RMSNormNoScale
from .vision import VisionModel, gelu

_NESTED_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.perception_emb_norm.",
)


def _insert_features(embeddings, mask, features, modality):
    count = int(mask.sum().item())
    if count != features.shape[0]:
        raise ValueError(
            f"{modality} features and tokens do not match: "
            f"tokens={count}, features={features.shape[0]}"
        )
    return masked_scatter_mlx(embeddings, mask, features.astype(embeddings.dtype))


class VisionAdapter(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(
            config.out_hidden_size, config.projector_hidden_size, bias=False
        )
        self.fc2 = nn.Linear(
            config.projector_hidden_size, config.projector_hidden_size, bias=False
        )

    def __call__(self, x: mx.array) -> mx.array:
        return gelu(self.fc2(gelu(self.fc1(x))))


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config.text_config)
        self.vision_tower = VisionModel(config.vision_config)
        self.vision_adapter = VisionAdapter(config)
        self.vision_projection = nn.Linear(
            config.projector_hidden_size,
            config.text_config.hidden_size,
            bias=False,
        )
        self.perception_emb_norm = RMSNormNoScale(config.text_config.rms_norm_eps)

    def _encode_vision(self, pixel_values, grid_thw, *, is_video=False):
        if grid_thw is None:
            modality = "video" if is_video else "image"
            raise ValueError(
                f"{modality}_grid_thw is required to encode Muse Glimmer {modality} inputs."
            )
        dtype = self.vision_tower.patch_embedder.patch_embedding.weight.dtype
        features = self.vision_tower(
            pixel_values.astype(dtype), grid_thw, is_video=is_video
        )
        features = self.vision_adapter(features)
        features = self.vision_projection(features)
        return self.perception_emb_norm(features)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ):
        language_model = self.language_model.model
        inputs_embeds = language_model.embed_norm(
            language_model.embed_tokens(input_ids)
        )
        video_values = kwargs.get("pixel_values_videos")
        image_grid = kwargs.get("image_grid_thw")
        video_grid = kwargs.get("video_grid_thw")
        if video_values is None and video_grid is not None and image_grid is None:
            video_values, pixel_values = pixel_values, None
        image_features = kwargs.get("cached_image_features")
        if image_features is not None and video_values is None:
            # A cached stream can already contain both modalities in token order.
            mask = (input_ids == self.config.image_token_id) | (
                input_ids == self.config.video_token_id
            )
            return InputEmbeddingsFeatures(
                inputs_embeds=_insert_features(
                    inputs_embeds, mask, image_features, "Image"
                )
            )
        if image_features is None and pixel_values is not None:
            image_features = self._encode_vision(pixel_values, image_grid)
        if image_features is not None:
            inputs_embeds = _insert_features(
                inputs_embeds,
                input_ids == self.config.image_token_id,
                image_features,
                "Image",
            )
        if video_values is not None:
            video_features = self._encode_vision(
                video_values, video_grid, is_video=True
            )
            inputs_embeds = _insert_features(
                inputs_embeds,
                input_ids == self.config.video_token_id,
                video_features,
                "Video",
            )
        return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        **kwargs,
    ):
        embeddings = self.get_input_embeddings(
            input_ids=input_ids, pixel_values=pixel_values, **kwargs
        )
        return self.language_model(
            input_ids,
            cache=cache,
            inputs_embeds=embeddings.inputs_embeds,
            capture_layer_ids=kwargs.get("capture_layer_ids"),
            logits_to_keep=kwargs.get("logits_to_keep"),
        )

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def sanitize(self, weights):
        sanitized = {}
        for key, value in weights.items():
            if "rotary_emb.inv_freq" in key:
                continue
            if key.startswith("model.language_model."):
                key = key.replace("model.language_model.", "language_model.model.", 1)
            elif key.startswith(_NESTED_VISION_PREFIXES):
                key = key[len("model.") :]
            elif key.startswith(("model.", "lm_head.")):
                key = "language_model." + key
            sanitized[key] = value
        return sanitized
