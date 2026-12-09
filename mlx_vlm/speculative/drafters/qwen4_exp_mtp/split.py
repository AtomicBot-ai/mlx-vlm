from typing import Dict

import mlx.core as mx

from ....fp8 import make_quantization_config
from ....models.qwen4_exp.fp8 import convert_qwen4_exp_fp8_weights
from ....models.qwen4_moe.config import TextConfig as Qwen4MoeTextConfig
from ..mtp_split import MTPSplitter
from .config import QWEN4_MOE_MODEL_TYPES
from .qwen4_exp_mtp import MTP_EXPERT_PROJECTIONS, MTP_PREFIXES, Qwen4ExpMTPDraftModel


def _remap_mtp_quantization(quantization: dict) -> dict:
    """Remap prefixed MTP per-layer quantization entries to drafter-relative keys."""
    remapped = {}
    for key, value in quantization.items():
        for prefix in MTP_PREFIXES:
            if key.startswith(prefix):
                remapped[key[len(prefix) :]] = value
                break
    for source, targets in MTP_EXPERT_PROJECTIONS.items():
        if source in remapped:
            for target in targets:
                remapped.setdefault(target, remapped[source])
    return {**quantization, **remapped}


class Qwen4ExpMTPSplitter(MTPSplitter):
    output_model_type = "qwen4_exp_mtp"
    draft_model_cls = Qwen4ExpMTPDraftModel
    tie_word_embeddings_default = False
    depth_field = "mtp_num_hidden_layers"
    block_size_extra = 1

    def read_text_config(self, source_config: dict) -> dict:
        text = super().read_text_config(source_config)
        model_type = text.get("model_type") or source_config.get("model_type")
        if model_type in QWEN4_MOE_MODEL_TYPES:
            # Keep checkpoint metadata such as quantization alongside the MoE defaults.
            text.update(Qwen4MoeTextConfig.from_dict(text).to_dict())
        return text

    def select_keys(self, key: str, text_config: dict) -> bool:
        del text_config
        return key.startswith(MTP_PREFIXES)

    def should_quantize_key(self, key: str) -> bool:
        return super().should_quantize_key(key) and not key.endswith(
            "layers.0.mlp.gate.weight"
        )

    def rename(
        self, tensors: Dict[str, mx.array], text_config: dict
    ) -> Dict[str, mx.array]:
        del text_config
        return convert_qwen4_exp_fp8_weights(tensors)

    def quantization_from_source(self, tensors, source_config):
        if not any(key.endswith(".scales") for key in tensors):
            return None
        quantization = source_config.get("quantization")
        if quantization is None:
            quantization = make_quantization_config(source_config)
        if quantization is not None:
            quantization = _remap_mtp_quantization(quantization)
        return quantization


def split_qwen4_exp_mtp(source: str, output: str, **kwargs):
    return Qwen4ExpMTPSplitter().split(source, output, **kwargs)
