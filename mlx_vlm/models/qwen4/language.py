from ..qwen3_5.language import Qwen3_5MLP
from ..qwen4_exp.language import LanguageModel as Qwen4ExpLanguageModel
from ..qwen4_exp.language import Qwen4ExpDecoderLayer, Qwen4ExpModel


class Qwen4MLP(Qwen3_5MLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size)


class Qwen4DecoderLayer(Qwen4ExpDecoderLayer):
    mlp_class = Qwen4MLP


class Qwen4Model(Qwen4ExpModel):
    decoder_layer_class = Qwen4DecoderLayer


class LanguageModel(Qwen4ExpLanguageModel):
    model_class = Qwen4Model
