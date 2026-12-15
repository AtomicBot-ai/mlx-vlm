from ..qwen3_5_text.language import LanguageModel as Qwen3_5TextLanguageModel
from ..qwen4_exp.language import LanguageModel as Qwen4ExpLanguageModel
from ..qwen4_exp.qwen4_exp import Model as Qwen4ExpModel
from ..qwen4_text.qwen4_text import Model as Qwen4TextModel


class LanguageModel(Qwen4ExpLanguageModel):
    get_rope_index = Qwen3_5TextLanguageModel.get_rope_index


class Model(Qwen4TextModel):
    language_model_class = LanguageModel
    sanitize = Qwen4ExpModel.sanitize
    model_path = Qwen4ExpModel.model_path
    quantization_path_aliases = Qwen4ExpModel.quantization_path_aliases
