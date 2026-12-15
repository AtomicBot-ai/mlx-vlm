from transformers import PreTrainedTokenizerFast

from ..base import install_auto_processor_patch
from .config import ModelConfig
from .qwen4_moe_text import LanguageModel, Model

install_auto_processor_patch("qwen4_moe_text", PreTrainedTokenizerFast)
