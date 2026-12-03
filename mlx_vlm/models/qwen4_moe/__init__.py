from ..base import install_auto_processor_patch
from ..qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from ..qwen4_exp.language import LanguageModel
from ..qwen4_exp.qwen4_exp import Model
from ..qwen4_exp.vision import VisionModel
from .config import ModelConfig, TextConfig, VisionConfig

install_auto_processor_patch("qwen4_moe", Qwen3VLProcessor)
