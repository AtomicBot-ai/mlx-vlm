from ..base import install_auto_processor_patch
from ..qwen4_exp.vision import VisionModel
from .config import ModelConfig, TextConfig, VisionConfig
from .language import LanguageModel
from .processing_qwen4 import Qwen4Processor
from .qwen4 import Model

install_auto_processor_patch("qwen4", Qwen4Processor)
