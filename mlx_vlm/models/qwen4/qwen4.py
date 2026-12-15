import mlx.nn as nn

from ..qwen3_5.qwen3_5 import Model as Qwen3_5Model
from ..qwen3_5.qwen3_5 import sanitize_key
from ..qwen3_5_text.qwen3_5_text import sanitize_key as sanitize_text_key
from ..qwen4_exp.vision import VisionModel
from .language import LanguageModel


class Model(Qwen3_5Model):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        if config.tie_word_embeddings is not None:
            config.text_config.tie_word_embeddings = config.tie_word_embeddings
        self.vision_tower = VisionModel(config.vision_config)
        self.language_model = LanguageModel(config.text_config, config)

    def sanitize(self, weights):
        text_config = getattr(self.config, "text_config", self.config)
        sanitized = {}
        for key, value in weights.items():
            if "mtp." in key:
                continue
            key = sanitize_text_key(sanitize_key(key))
            if (
                text_config.tie_word_embeddings
                and key == "language_model.lm_head.weight"
            ):
                continue
            if "conv1d.weight" in key and value.shape[-1] != 1:
                value = value.moveaxis(2, 1)
            if key.endswith("patch_embed.proj.weight") and value.ndim == 5:
                channels = self.config.vision_config.in_channels
                if value.shape[-1] != channels and value.shape[1] == channels:
                    value = value.transpose(0, 2, 3, 4, 1)
            sanitized[key] = value
        return sanitized

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate
