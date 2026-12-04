from dataclasses import dataclass
from typing import Dict, Optional

from ..qwen4_moe.config import TextConfig
from ..qwen4_text.config import sanitize_quantization_config


@dataclass
class ModelConfig(TextConfig):
    quantization: Optional[Dict] = None
    quantization_config: Optional[Dict] = None
    model_path: Optional[str] = None

    def __post_init__(self):
        super().__post_init__()
        self.quantization = sanitize_quantization_config(self.quantization)
        self.quantization_config = sanitize_quantization_config(
            self.quantization_config
        )
