import re

import mlx.nn as nn

from ..qwen3_5 import Model as Qwen3_5Model
from ..qwen3_5.qwen3_5 import sanitize_key
from ..switch_layers import (
    move_expert_projection,
    split_expert_projection,
    stack_expert_projection,
)
from .config import ModelConfig
from .fp8 import convert_qwen4_exp_fp8_weights
from .language import LanguageModel
from .vision import VisionModel

_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)(?=\.)")


class Model(Qwen3_5Model):
    def __init__(self, config: ModelConfig):
        nn.Module.__init__(self)
        self.config = config
        if getattr(config, "tie_word_embeddings", None) is not None:
            config.text_config.tie_word_embeddings = config.tie_word_embeddings
        self.vision_tower = VisionModel(config.vision_config)
        self.language_model = LanguageModel(config.text_config, config)

    @property
    def model_path(self):
        return getattr(self, "_model_path", None)

    @model_path.setter
    def model_path(self, value):
        from .ple_storage import OffloadedNGramEmbedding

        self._model_path = value
        # The shared loader sets this after evaluating resident parameters.
        # Expose the original lazy tables for saving/conversion; lookups still
        # use mapped rows, so ordinary inference never evaluates those tables.
        for layer in self.language_model.layers:
            ple = getattr(layer, "ple", None)
            if ple is not None:
                for shard in getattr(ple.ple_embedding.ngram_embedding, "shards", ()):
                    if isinstance(shard, OffloadedNGramEmbedding):
                        shard.restore_parameters()

    def sanitize(self, weights):
        text_config = getattr(self.config, "text_config", self.config)
        # The MTP predictor is a separate speculative artifact and is not part
        # of the base conditional-generation model.
        weights = {key: value for key, value in weights.items() if "mtp." not in key}
        weights = convert_qwen4_exp_fp8_weights(weights)
        if text_config.ple_storage:
            weights = {
                key: value
                for key, value in weights.items()
                if ".ple.ple_embedding.ngram_embedding." not in key
            }

        if text_config.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
            weights.pop("language_model.lm_head.weight", None)

        source_keys = {key: key for key in weights if ".ngram_embedding." in key}

        # Text-only checkpoints omit the multimodal language_model prefix.
        if not hasattr(self.config, "text_config"):

            def text_key(key):
                if key.startswith("model.") and not key.startswith(
                    "model.language_model."
                ):
                    return "model.language_model." + key[6:]
                return key

            source_keys = {text_key(key): source for key, source in source_keys.items()}
            weights = {text_key(key): value for key, value in weights.items()}

        for layer_idx in range(text_config.num_hidden_layers):
            prefix = f"model.language_model.layers.{layer_idx}.mlp"
            for name in ("gate_proj", "up_proj", "down_proj"):
                stack_expert_projection(
                    weights,
                    f"{prefix}.experts",
                    name,
                    f"{prefix}.switch_mlp.{name}",
                    text_config.num_experts,
                )
            gate_up_key = f"{prefix}.experts.gate_up_proj"
            if gate_up_key in weights or f"{gate_up_key}.weight" in weights:
                for name in ("gate_up_proj", "down_proj"):
                    key = f"{prefix}.experts.{name}"
                    if f"{key}_scales" in weights:
                        weights[f"{key}.scales"] = weights.pop(f"{key}_scales")
                split_expert_projection(
                    weights,
                    gate_up_key,
                    [f"{prefix}.switch_mlp.gate_proj", f"{prefix}.switch_mlp.up_proj"],
                )
                move_expert_projection(
                    weights,
                    f"{prefix}.experts.down_proj",
                    f"{prefix}.switch_mlp.down_proj",
                )

        sanitized = {}
        ngram_sources = {}
        for key, value in weights.items():
            source_key = source_keys.get(key)
            key = sanitize_key(key)
            key = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1", key)
            if key.endswith(".ngram_embedding.weight"):
                # save_original_format=False stores one runtime embedding
                # instead of the original checkpoint's row shards.
                base, remainder = divmod(value.shape[0], text_config.split_ngram_parts)
                offset = 0
                for index in range(text_config.split_ngram_parts):
                    size = base + (index < remainder)
                    shard_key = key.removesuffix("weight") + f"shards.{index}.weight"
                    sanitized[shard_key] = value[offset : offset + size]
                    ngram_sources[shard_key] = (source_key, offset)
                    offset += size
                continue
            if source_key is not None and key.endswith(".weight"):
                ngram_sources[key] = (source_key, 0)
            if "conv1d.weight" in key and value.shape[-1] != 1:
                value = value.moveaxis(2, 1)
            if key.endswith("patch_embed.proj.weight") and value.ndim == 5:
                channels = self.config.vision_config.in_channels
                if value.shape[-1] != channels and value.shape[1] == channels:
                    value = value.transpose(0, 2, 3, 4, 1)
            sanitized[key] = value
        from .ple_storage import offload_ngram_embeddings

        offload_ngram_embeddings(self, sanitized, ngram_sources)
        return sanitized

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate
