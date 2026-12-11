import mlx.nn as nn

from ..qwen3_5_text.language import LanguageModel as Qwen3_5TextLanguageModel
from ..qwen3_5_text.qwen3_5_text import Model as Qwen3_5TextModel
from ..qwen4.language import LanguageModel as Qwen4LanguageModel
from ..qwen4.qwen4 import Model as Qwen4Model


class LanguageModel(Qwen4LanguageModel):
    get_rope_index = Qwen3_5TextLanguageModel.get_rope_index


class Model(Qwen3_5TextModel):
    language_model_class = LanguageModel

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.model_type = config.model_type
        self.language_model = self.language_model_class(config, config)

    sanitize = Qwen4Model.sanitize
