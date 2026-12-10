from dataclasses import dataclass
from typing import Dict, Optional

from ..qwen3_5.qwen3_5 import sanitize_key
from ..qwen3_5_text.qwen3_5_text import sanitize_key as sanitize_text_key
from ..qwen4.config import TextConfig


def sanitize_quantization_config(config):
    if not isinstance(config, dict):
        return config
    return {
        sanitize_text_key(sanitize_key(key)): value for key, value in config.items()
    }


@dataclass
class ModelConfig(TextConfig):
    quantization: Optional[Dict] = None
    quantization_config: Optional[Dict] = None

    def __post_init__(self):
        super().__post_init__()
        self.quantization = sanitize_quantization_config(self.quantization)
        self.quantization_config = sanitize_quantization_config(
            self.quantization_config
        )
