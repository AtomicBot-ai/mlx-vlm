import re
from itertools import accumulate

import mlx.core as mx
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
_LM_NGRAM_HEAD_RE = re.compile(r"\.ngram_embedding\.(\d+)(?=\.)")
# Norms stored as `1 + w` in mlx-lm's qwen4_exp layout; mlx-vlm keeps `w`
# and adds 1 in float32. `linear_attn.norm.weight` is not folded.
_LM_FOLDED_NORMS = (
    ".q_layernorm.weight",
    ".k_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".hc_norm.weight",
    ".norm_key.weight",
    ".norm_query.weight",
    ".norm_conv.weight",
)
_NGRAM_CONSTANTS = (
    "layer_multipliers",
    "ngram_heads_vocab_sizes",
    "ngram_heads_offsets",
)


def _is_mlx_lm_layout(weights) -> bool:
    """Return whether weights use mlx-lm's qwen4_exp checkpoint layout."""
    return (
        any(k.startswith("model.layers.") for k in weights)
        and not any(
            k.startswith(("language_model.", "model.language_model.")) for k in weights
        )
        and not any(
            ".block_inject_weight." in k
            or ".mlp.experts." in k
            or ".ngram_embedding.shard_" in k
            for k in weights
        )
    )


def _from_mlx_lm_layout(model, weights, source_keys):
    """Convert mlx-lm's qwen4_exp layout into mlx-vlm's layout."""
    out = {}
    remapped_sources = {}
    derived = []
    has_vision = hasattr(model, "vision_tower")
    for key, value in weights.items():
        if key.startswith("model.vision_tower."):
            if has_vision:
                out["vision_tower." + key[len("model.vision_tower.") :]] = value
            continue
        if key.startswith(("vision_tower.", "model.visual.")):
            if has_vision:
                out[key] = value
            continue
        if key.endswith(_LM_FOLDED_NORMS):
            value = value.astype(mx.float32) - 1.0
            derived.append(value)
        new_key = _LM_NGRAM_HEAD_RE.sub(r".ngram_embedding.shards.\1", key)
        if new_key.startswith(("model.", "lm_head.")):
            new_key = "language_model." + new_key
        if key in source_keys:
            remapped_sources[new_key] = source_keys[key]
        out[new_key] = value

    language_model = getattr(model, "language_model", None)
    if language_model is not None:
        for name, module in language_model.named_modules():
            path = f"language_model.{name}" if name else "language_model"
            if "block_inject_weight" in module and "input_mix_weight_down" in module:
                down = f"{path}.input_mix_weight_down"
                if f"{down}.weight" not in out:
                    continue
                rows = module.input_mix_weight_down.weight.shape[0]
                inject_rows = module.block_inject_weight.weight.shape[0]
                if out[f"{down}.weight"].shape[0] != rows + inject_rows:
                    raise ValueError(
                        f"{down}.weight has {out[f'{down}.weight'].shape[0]} rows, "
                        f"expected {rows + inject_rows} for merged block_inject_weight"
                    )
                for part in ("weight", "scales", "biases"):
                    if (merged := out.pop(f"{down}.{part}", None)) is not None:
                        out[f"{down}.{part}"] = merged[:rows]
                        out[f"{path}.block_inject_weight.{part}"] = merged[rows:]
                        derived.append(out[f"{down}.{part}"])
                        derived.append(out[f"{path}.block_inject_weight.{part}"])
            if name.endswith("ple_embedding"):
                # mlx-lm validates and drops these config-derived hash constants.
                for constant in _NGRAM_CONSTANTS:
                    out.setdefault(f"{path}.{constant}", getattr(module, constant))

    if derived:
        mx.eval(derived)
    return out, remapped_sources


def _bind_per_head_ngram_tables(model, weights, *, required: bool) -> bool:
    """Rebind ShardedEmbedding shards to match per-head prime table sizes."""
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return False
    bound = False
    for name, module in language_model.named_modules():
        table = (
            module.get("ngram_embedding") if name.endswith("ple_embedding") else None
        )
        if table is None or not hasattr(table, "shard_offsets"):
            continue
        prefix = f"language_model.{name}.ngram_embedding.shards."
        sizes = module.ngram_heads_vocab_sizes.tolist()
        count = sum(k.startswith(prefix) and k.endswith(".weight") for k in weights)
        if count == 0:
            continue
        heads = [weights.get(f"{prefix}{h}.weight") for h in range(len(sizes))]
        if count != len(sizes) or any(
            t is None or t.shape[0] != s for t, s in zip(heads, sizes)
        ):
            if required:
                raise ValueError(
                    f"language_model.{name} n-gram tables do not match "
                    f"configured head sizes ({sizes})"
                )
            continue
        bound = True
        if table.shard_sizes == tuple(sizes):
            continue
        table.shard_sizes = tuple(sizes)
        table.shards = [nn.Embedding(size, table.dims) for size in sizes]
        table.shard_offsets = tuple(accumulate(sizes, initial=0))
    return bound


def _packed_like_mix_down(weights) -> frozenset[str]:
    """Return block_inject_weight paths packed identically to input_mix_weight_down."""
    found = set()
    for key in weights:
        if not key.endswith(".block_inject_weight.scales"):
            continue
        inject = key[: -len(".scales")]
        down = inject[: -len("block_inject_weight")] + "input_mix_weight_down"
        if (
            all(
                f"{down}.{part}" in weights
                and weights[f"{inject}.{part}"].shape[-1]
                == weights[f"{down}.{part}"].shape[-1]
                for part in ("weight", "scales")
            )
            and (f"{inject}.biases" in weights) == (f"{down}.biases" in weights)
            and weights[f"{inject}.scales"].dtype == weights[f"{down}.scales"].dtype
        ):
            found.add(inject)
    return frozenset(found)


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

    def quantization_path_aliases(self, path: str) -> tuple[str, ...]:
        aliases = []
        short = path.removeprefix("language_model.")
        inject_paths = getattr(self, "_mlx_lm_block_inject_paths", ())
        if path in inject_paths:
            down = short[: -len("block_inject_weight")] + "input_mix_weight_down"
            aliases.append(down)
            if path.startswith("language_model."):
                aliases.append(f"language_model.{down}")
        if getattr(self, "_per_head_ngram_tables", False):
            head, sep, index = short.rpartition(".ngram_embedding.shards.")
            if sep and index.isdigit():
                aliases.append(f"{head}.ngram_embedding.{index}")
                if path.startswith("language_model."):
                    aliases.append(f"language_model.{head}.ngram_embedding.{index}")
        if path.startswith("vision_tower."):
            aliases.append(f"model.{path}")
        return tuple(dict.fromkeys(aliases))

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
            for suffix in ("weight", "scales", "biases"):
                weights.pop(f"lm_head.{suffix}", None)
                weights.pop(f"language_model.lm_head.{suffix}", None)

        source_keys = {key: key for key in weights if ".ngram_embedding." in key}

        lm_layout = _is_mlx_lm_layout(weights)
        if lm_layout:
            weights, source_keys = _from_mlx_lm_layout(self, weights, source_keys)
        self._per_head_ngram_tables = _bind_per_head_ngram_tables(
            self, weights, required=lm_layout
        )
        self._mlx_lm_block_inject_paths = _packed_like_mix_down(weights)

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
