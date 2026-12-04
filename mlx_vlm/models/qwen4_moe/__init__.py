from ..base import install_auto_processor_patch
from ..qwen4.processing_qwen4 import Qwen4Processor
from ..qwen4_exp.language import LanguageModel
from ..qwen4_exp.qwen4_exp import Model
from ..qwen4_exp.vision import VisionModel
from .config import ModelConfig, TextConfig, VisionConfig

install_auto_processor_patch("qwen4_moe", Qwen4Processor)
