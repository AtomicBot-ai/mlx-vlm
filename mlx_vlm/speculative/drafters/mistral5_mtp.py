"""Mistral 5's bundled, recurrently applied multi-token prediction head."""

from dataclasses import dataclass, replace

import mlx.core as mx
import mlx.nn as nn

from ...models.base import BaseModelConfig
from ...models.cache import KVCache
from ...models.mistral5.attention import SparseAttention
from ...models.mistral5.config import TextConfig
from ...models.mistral5.language import RMSNorm, ShortcutMoE
from ...models.mistral5.weights import apply_scales, pack_experts, partition_experts
from .mtp_base import AutoregressiveMTPDraftModel
from .mtp_split import MTPSplitter


@dataclass
class ModelConfig(BaseModelConfig):
    text_config: TextConfig
    block_size: int
    model_type: str = "mistral5_mtp"

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            self.text_config = TextConfig.from_dict(self.text_config)


class MTPBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.shortcut = config.mtp.get("shortcut_moe", False)
        self.attention = SparseAttention(replace(config, dsa=config.mtp["dsa"]))
        self.ffn = ShortcutMoE(config, use_shortcut=self.shortcut)

    def __call__(self, x, cache=None, **kwargs):
        residual = x + self.attention(self.attention_norm(x), cache)
        normed = self.ffn_norm(residual)
        return residual + self.ffn(normed, x if self.shortcut else normed).astype(
            x.dtype
        )


class Model(AutoregressiveMTPDraftModel):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        text = config.text_config
        d = text.hidden_size
        self.fc = nn.Linear(2 * d, d, bias=False)
        self.pre_fc_norm_embedding = RMSNorm(d, eps=text.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(d, eps=text.rms_norm_eps)
        self.layers = [MTPBlock(text) for _ in range(text.mtp["n_layers"])]
        self.norm = RMSNorm(d, eps=text.rms_norm_eps)

    def sanitize(self, weights):
        return partition_experts(weights, self.config.text_config.moe)

    def make_cache(self):
        return [KVCache() for _ in self.layers]

    def _forward_hidden(self, token_embed, hidden, tokens, cache):
        h = mx.concatenate(
            [self.pre_fc_norm_embedding(token_embed), self.pre_fc_norm_hidden(hidden)],
            axis=-1,
        )
        h = self.fc(h)
        for i, layer in enumerate(self.layers):
            h = layer(h, cache=cache[i] if cache is not None else None)
        h = self.norm(h)
        return h, h


class Mistral5MTPSplitter(MTPSplitter):
    output_model_type = "mistral5_mtp"
    tokenizer_files = ("tekken.json",)

    def select_keys(self, key, text_config):
        return key.startswith("mtp_")

    def depth(self, text_config):
        return text_config["mtp"]["depth"]

    def should_quantize_key(self, key):
        # The routed experts are already packed in MXFP4.
        return (
            super().should_quantize_key(key)
            and ".experts." not in key
            and not key.endswith(".gate.weight")
        )

    def run_sanitize(self, weights, text_config):
        apply_scales(weights)
        out = {}
        for i in range(text_config["mtp"]["n_layers"]):
            pack_experts(
                weights,
                f"mtp_layers.{i}.",
                f"layers.{i}.ffn.",
                text_config["moe"]["num_experts"],
                out,
            )
        mapping = {
            "mtp_norm_e": "pre_fc_norm_embedding",
            "mtp_norm_h": "pre_fc_norm_hidden",
            "mtp_linear": "fc",
            "mtp_norm": "norm",
        }
        for k, v in weights.items():
            root, rest = k.split(".", 1)
            if root == "mtp_layers":
                layer, name = rest.split(".", 1)
                if not name.startswith(("attention_norm.", "attention.", "ffn_norm.")):
                    name = "ffn." + name
                out[f"layers.{layer}.{name}"] = v
            else:
                out[f"{mapping[root]}.{rest}"] = v
        return partition_experts(out, text_config["moe"])
