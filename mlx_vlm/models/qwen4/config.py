from dataclasses import dataclass, field
from typing import ClassVar, Dict, List, Optional

from ..qwen3_5.config import TextConfig as Qwen3_5TextConfig
from ..qwen3_vl.config import _config_kwargs
from ..qwen4_exp.config import ModelConfig as Qwen4ExpModelConfig
from ..qwen4_exp.config import VisionConfig as Qwen4ExpVisionConfig


def normalize_rope_parameters(parameters):
    parameters = dict(parameters or {})
    parameters.setdefault("type", parameters.pop("rope_type", "default"))
    parameters.setdefault("rope_theta", 10000.0)
    parameters.setdefault("partial_rotary_factor", 1.0)
    parameters.setdefault("mrope_section", [11, 11, 10])
    return parameters


@dataclass
class TextConfig(Qwen3_5TextConfig):
    model_type: str = "qwen4_text"
    hidden_size: int = 2048
    intermediate_size: int = 12288
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    linear_num_value_heads: int = 32
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 32768
    hc_count: int = 4
    hc_lowrank: int = 320
    layer_types: Optional[List[str]] = None
    indexer_n_heads: int = 16
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 256
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    hidden_act: str = "silu"
    output_gate_type: Optional[str] = None
    rope_parameters: Optional[Dict] = None

    # The shared decoder checks this to install optional PLE layers. Dense
    # Qwen4 has no PLE, so it is not a serialized configuration field.
    ple_layer_ids: ClassVar[tuple] = ()

    def __post_init__(self):
        self.rope_parameters = normalize_rope_parameters(self.rope_parameters)
        super().__post_init__()
        if self.layer_types is None:
            self.layer_types = [
                (
                    "linear_attention"
                    if (i + 1) % self.full_attention_interval
                    else "qwen_sparse_attention"
                )
                for i in range(self.num_hidden_layers)
            ]
        self.layer_types = [
            (
                "qwen_sparse_attention"
                if kind in {"full_attention", "indexed_attention"}
                else kind
            )
            for kind in self.layer_types
        ]
        if len(self.layer_types) != self.num_hidden_layers or set(self.layer_types) - {
            "linear_attention",
            "qwen_sparse_attention",
        }:
            raise ValueError(
                "Qwen4 requires one linear or indexed attention type per layer"
            )
        self.output_gate_type = self.output_gate_type or self.hidden_act
        if self.output_gate_type not in {"sigmoid", "silu"}:
            raise ValueError("Qwen4 output_gate_type must be 'sigmoid' or 'silu'")
        if self.hidden_act != "silu":
            raise ValueError("Qwen4 supports hidden_act='silu'")
        if self.hc_count <= 1 or self.intermediate_size <= 0:
            raise ValueError("Qwen4 requires hc_count > 1 and intermediate_size > 0")
        indexer_values = (
            self.indexer_n_heads,
            self.indexer_kv_heads,
            self.indexer_head_dim,
            self.indexer_budget,
            self.indexer_compress_ratio,
        )
        if any(value is None or value <= 0 for value in indexer_values):
            raise ValueError("Qwen4 indexer fields must be positive")
        if (
            self.indexer_kv_heads != 1
            or self.indexer_budget % self.indexer_compress_ratio
        ):
            raise ValueError(
                "Qwen4 requires one indexer KV head and a budget divisible by the compression ratio"
            )
        rotary_dim = int(self.head_dim * self.rope_parameters["partial_rotary_factor"])
        if rotary_dim > self.indexer_head_dim:
            raise ValueError("Qwen4 rotary dimensions must fit the indexer head")


@dataclass
class VisionConfig(Qwen4ExpVisionConfig):
    model_type: str = "qwen4_vision"
    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    out_hidden_size: int = 2048
    patch_size: int = 16
    spatial_patch_size: int = 16


@dataclass
class ModelConfig(Qwen4ExpModelConfig):
    text_config: TextConfig = field(default_factory=TextConfig)
    vision_config: VisionConfig = field(default_factory=VisionConfig)
    model_type: str = "qwen4"
    tie_word_embeddings: Optional[bool] = None

    text_config_class: ClassVar[type] = TextConfig
    vision_config_class: ClassVar[type] = VisionConfig

    @classmethod
    def from_dict(cls, params):
        params = dict(params)
        for name, config_class in (
            ("text_config", cls.text_config_class),
            ("vision_config", cls.vision_config_class),
        ):
            value = params.get(name)
            if value is None or isinstance(value, dict):
                params[name] = config_class.from_dict(value or {})
        return cls(**_config_kwargs(cls, params))
