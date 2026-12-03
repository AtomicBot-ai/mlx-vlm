from ..base import install_auto_processor_patch
from ..qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from ..qwen4_exp.vision import VisionModel
from .config import ModelConfig, TextConfig, VisionConfig
from .language import LanguageModel
from .qwen4 import Model

install_auto_processor_patch("qwen4", Qwen3VLProcessor)
