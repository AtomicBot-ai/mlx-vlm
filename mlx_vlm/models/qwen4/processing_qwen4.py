from pathlib import Path

from ..base import load_chat_template
from ..qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor


class Qwen4Processor(Qwen3VLProcessor):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        processor = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        if processor.chat_template is None:
            # Official Qwen4 checkpoints keep the Jinja template for string-based
            # generation in tokenizer-compat, beside the native chat encoder.
            load_chat_template(
                processor.tokenizer,
                Path(pretrained_model_name_or_path) / "tokenizer-compat",
            )
            processor.chat_template = processor.tokenizer.chat_template
        return processor
