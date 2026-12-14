import mlx.nn as nn

from ..llama.llama import Model as LlamaModel
from .config import ModelConfig
from .language import LanguageModel


class Model(LlamaModel):
    supports_rotating_kv_cache = True

    def __init__(self, config: ModelConfig):
        nn.Module.__init__(self)
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config)

    def __call__(self, input_ids, pixel_values=None, mask=None, cache=None, **kwargs):
        if mask is not None:
            kwargs["mask"] = mask
        return self.language_model(input_ids, cache=cache, **kwargs)

    def make_cache(self):
        return self.language_model.make_cache()
