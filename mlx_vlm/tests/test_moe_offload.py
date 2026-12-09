"""MoE checkpoint repacking, expert offload, and output parity."""

import dataclasses
import json
import math
import shutil
import threading
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_vlm.models import deepseek_v3, diffusion_gemma, inkling2, laguna, minimax
from mlx_vlm.models.diffusion_gemma.language import DecoderLayer as DiffusionGemmaLayer
from mlx_vlm.models.diffusion_gemma.language import Experts as DiffusionGemmaExperts
from mlx_vlm.models.hy_v4.fused_switch_glu import FusedSwitchGLU
from mlx_vlm.models.inkling.language import InklingSwitchGLU
from mlx_vlm.models.laguna.language import LagunaPackedSwitchGLU
from mlx_vlm.models.minimax_m3_vl.language import (
    MiniMaxPackedSwitchGLU,
    MiniMaxSwiGLUOAI,
)
from mlx_vlm.models.openai_privacy_filter.config import (
    ModelConfig as PrivacyFilterConfig,
)
from mlx_vlm.models.openai_privacy_filter.openai_privacy_filter import (
    Experts as PrivacyFilterExperts,
)
from mlx_vlm.models.switch_layers import SwitchGLU
from mlx_vlm.moe_offload import ExpertStore, patch_model, plan, repack
from mlx_vlm.utils import load_model, save_weights


@pytest.fixture(params=[None, mx.cpu], ids=["default", "cpu"])
def offload_device(request):
    with mx.stream(request.param or mx.default_device()):
        yield


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("scale_name", ["weight_scale_2", "weight_global_scale"])
@pytest.mark.parametrize("scale_layout", ["scalar", "expert", "expert_column", "row"])
@pytest.mark.parametrize("decode", [False, True])
def test_native_nvfp4_global_scales_survive_repack(
    tmp_path, fused, scale_name, scale_layout, decode, offload_device
):
    from mlx.utils import tree_flatten

    from mlx_vlm.quantization.nvfp4 import replace_scaled_quantized_linears

    model = nn.Module()
    model.model = nn.Module()
    layer = nn.Module()
    layer.switch_mlp = (LagunaPackedSwitchGLU if fused else SwitchGLU)(64, 64, 4)
    model.model.layers = [layer]
    nn.quantize(model, mode="nvfp4", group_size=16, bits=4)
    scales = {}
    for path, value in tree_flatten(model.parameters()):
        if path.endswith(".weight"):
            scale = mx.array([0.137, 0.348, 0.779, 0.29])
            if scale_layout == "scalar":
                scale = mx.array(0.137)
            elif scale_layout == "expert_column":
                scale = scale[:, None]
            elif scale_layout == "row":
                # Sanitizing separately scaled gate/up weights produces this
                # layout. Vary every row so copying or swapping halves fails.
                scale = scale[:, None] * mx.linspace(0.7, 1.3, value.shape[-2])
            scales[path.removesuffix("weight") + scale_name] = scale
    replace_scaled_quantized_linears(model, scales)
    x = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
    indices = mx.array([[[0, 1], [2, 3], [0, 3]]])
    if decode:
        x, indices = x[:, :1], indices[:, :1]
    expected = layer.switch_mlp(x, indices)
    mx.eval(expected)
    build, out = tmp_path / "build", tmp_path / "out"
    save_weights(str(build), model)
    (build / "config.json").write_text(
        json.dumps({"quantization": {"group_size": 16, "bits": 4, "mode": "nvfp4"}})
    )
    repack(str(build), str(out))
    patch_model(model, str(out), expert_cache_gb=0.00001)
    actual = layer.switch_mlp(x, indices)
    _assert_offload_parity(expected, actual)
    # The same experts must still produce the same result after eviction/reload.
    _assert_offload_parity(expected, layer.switch_mlp(x, indices))


def _deepseek_config():
    return deepseek_v3.ModelConfig(
        model_type="deepseek_v3",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        routed_scaling_factor=2.5,
        kv_lora_rank=16,
        q_lora_rank=24,
        qk_rope_head_dim=16,
        v_head_dim=16,
        qk_nope_head_dim=16,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        moe_layer_freq=1,
        first_k_dense_replace=1,
        max_position_embeddings=256,
        rms_norm_eps=1e-05,
        rope_scaling=None,
        attention_bias=False,
    )


def _build_and_repack(
    root, model=None, config=None, quant_paths=("switch_mlp",), mode="affine"
):
    if model is None:
        config = _deepseek_config()
        model = deepseek_v3.Model(config)
    mx.eval(model.parameters())
    group_size = 16 if mode == "nvfp4" else 32
    nn.quantize(
        model,
        group_size=group_size,
        bits=4,
        mode=mode,
        class_predicate=lambda path, module: any(q in path for q in quant_paths)
        and hasattr(module, "to_quantized"),
    )
    mx.eval(model.parameters())
    config = dict(config) if isinstance(config, dict) else dataclasses.asdict(config)
    config["quantization"] = dict(group_size=group_size, bits=4, mode=mode)
    build, offload = root / "build", root / "offload"
    save_weights(str(build), model)
    (build / "config.json").write_text(json.dumps(config))
    repack(str(build), str(offload))
    return build, offload


def _assert_offload_parity(resident, offloaded):
    # Batched versus looped matmul has a different GEMM reduction order.
    mx.eval(resident, offloaded)
    relative_error = float(mx.abs(resident - offloaded).max()) / float(
        mx.abs(resident).max()
    )
    assert (
        relative_error < 0.02
    ), f"offloaded output diverged: {relative_error:.4f} relative"


@pytest.mark.parametrize("family", ["deepseek_v3", "laguna"])
def test_offload_loads_with_resident_parity(tmp_path, family):
    # Separate projections and fused gate_up_proj both go through the real loader.
    if family == "deepseek_v3":
        build, offload = _build_and_repack(tmp_path)
    else:
        config = laguna.ModelConfig(
            model_type="laguna",
            num_hidden_layers=2,
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=16,
            max_position_embeddings=256,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            mlp_only_layers=[],
        )
        build, offload = _build_and_repack(tmp_path, laguna.Model(config), config)
    prompt = mx.array([[1, 2, 3, 4, 5, 6]])
    resident = load_model(build)(prompt).logits
    mx.eval(resident)
    model = load_model(offload)
    store = getattr(model, "moe_offload_store", None)
    assert store is not None, "load_model did not auto-patch the offload directory"
    assert store.swapped == 2
    _assert_offload_parity(resident, model(prompt).logits)


def test_patch_model_raises_on_empty_offload_dir(tmp_path):
    (tmp_path / "experts").mkdir()
    (tmp_path / "offload_index.json").write_text(
        json.dumps({"layers": [], "num_experts": 4})
    )
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError):
        patch_model(nn.Module(), str(tmp_path))


def test_repack_raises_on_insufficient_disk_headroom(tmp_path):
    build, offload = tmp_path / "build", tmp_path / "offload"
    build.mkdir()
    (build / "model-00001-of-00001.safetensors").write_bytes(b"\0" * 1024)
    fake_usage = shutil.disk_usage(tmp_path)._replace(free=0)
    with patch("mlx_vlm.moe_offload.shutil.disk_usage", return_value=fake_usage):
        with pytest.raises(ValueError):
            repack(str(build), str(offload))
    assert not (offload / "experts" / "layer_0000.safetensors").exists()


def test_plan_partitions_stacked_and_shared_experts():
    names = [
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight",
        "language_model.model.layers.1.mlp.switch_mlp.gate_proj.scales",
        "language_model.model.layers.1.mlp.shared_experts.gate_proj.weight",
        "language_model.model.layers.2.mlp.experts.3.gate_proj.weight",
    ]
    result = plan(names)
    assert names[0] in result["resident"]
    assert names[3] in result["resident"]
    assert result["layers"] == [1, 2]
    assert result["experts"][1][0][2] == "STACK"
    assert result["experts"][2][0][0] == "e3.gate_proj.weight"


def test_plan_keeps_bundled_mtp_experts_out_of_decoder_layers():
    names = [
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
        "model.mtp.layers.0.mlp.experts.3.gate_proj.weight",
        "language_model.mtp.layers.0.mlp.experts.gate_up_proj.weight",
    ]
    result = plan(names)
    assert result["experts"][0] == [(None, names[0], "STACK")]
    assert set(names[1:]) <= set(result["resident"])


def test_expert_store_get_is_thread_safe(tmp_path):
    _, offload = _build_and_repack(tmp_path)
    store = ExpertStore(str(offload))
    reference = {(layer, j): store.get(layer, j) for layer in (1, 2) for j in range(4)}
    n_threads, n_iters = 8, 200
    errors = []
    results = [[] for _ in range(n_threads)]

    # mmap arrays must be evaluated on their loading thread. Workers collect
    # references; the main thread checks every returned tensor after joining.
    def worker(tid):
        for i in range(n_iters):
            layer, j = 1 + (i % 2), (i + tid) % 4
            try:
                val = store.get(layer, j)
                assert len(val) == 3
                results[tid].append(((layer, j), val))
            except Exception as error:
                errors.append(error)
                return

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert sum(map(len, results)) == n_threads * n_iters
    comparisons = []
    for thread_results in results:
        for key, val in thread_results:
            for got, want in zip(val, reference[key]):
                for g, w in zip(got, want):
                    assert (g is None) == (w is None)
                    if g is not None:
                        comparisons.append(mx.array_equal(g, w))
    # Check every returned tensor with one synchronization instead of thousands.
    assert mx.all(mx.stack(comparisons)).item()


def test_selected_experts_reload_once_and_survive_tiny_cache(tmp_path):
    _, offload = _build_and_repack(tmp_path)
    store = ExpertStore(str(offload), expert_cache_bytes=1)
    first = store.get_many(1, [0, 2, 0])
    mx.eval(first)
    assert store.stats()["resident_bytes"] <= 1
    # Both experts were evicted. Reloading them must parse the layer only once,
    # and eviction must not invalidate tensors returned to the current graph.
    with patch("mlx.core.load", wraps=mx.load) as load:
        second = store.get_many(1, [0, 2])
        assert load.call_count == 1
    for j in first:
        for got, want in zip(second[j], first[j]):
            for g, w in zip(got, want):
                if w is not None:
                    assert mx.array_equal(g, w).item()
    assert store.stats()["metadata_reloads"] == 1
    assert store.stats()["resident_bytes"] <= 1


def test_fused_switch_layer_offloads_correctly(tmp_path):
    class FusedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.switch_mlp = LagunaPackedSwitchGLU(32, 64, 4)

    class InnerModel(nn.Module):
        """Named ``model`` so paths read ``model.layers.N...``, matching
        the ``\\.layers\\.`` regex repack()/patch_model() rely on."""

        def __init__(self):
            super().__init__()
            self.router = nn.Linear(32, 4, bias=False)
            self.layers = [FusedMLP()]

    class FusedTestModel(nn.Module):
        """One MoE layer, fused switch_mlp, top-2-of-4 routing."""

        def __init__(self, config):
            super().__init__()
            self.config = config
            self.model_type = "fused_test_model"
            self.model = InnerModel()

        def __call__(self, x):
            g = self.model.router(x)
            indices = mx.argsort(-g, axis=-1)[..., :2].astype(mx.uint32)
            weights = mx.softmax(mx.take_along_axis(g, indices, axis=-1), axis=-1)
            y = self.model.layers[0].switch_mlp(x, indices)
            return (y * weights[..., None]).sum(-2)

    model = FusedTestModel({"model_type": "fused_test_model"})
    _, offload = _build_and_repack(tmp_path, model, model.config)
    x = mx.random.normal((3, 32))
    mx.eval(x)
    resident = model(x)
    mx.eval(resident)
    # Direct patching remains separate from registry-based loading above.
    store = patch_model(model, str(offload))
    assert store.swapped == 1
    _assert_offload_parity(resident, model(x))


def test_patch_model_raises_on_missing_expert_layer_file(tmp_path):
    _, offload = _build_and_repack(tmp_path)
    files = sorted((offload / "experts").iterdir())
    assert len(files) >= 2
    files[0].unlink()
    model = deepseek_v3.Model(_deepseek_config())
    mx.eval(model.parameters())
    with pytest.raises(ValueError, match="(?i)missing"):
        patch_model(model, str(offload))


def _minimax_raw_build(tmp_path):
    """A MiniMax-M2 checkpoint in its raw (Mixtral-style) upstream naming,
    which sends repack() down the sanitize() fallback path."""
    config = minimax.ModelConfig(
        model_type="minimax_m2",
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        num_experts_per_tok=2,
        num_local_experts=4,
        shared_intermediate_size=128,
        num_hidden_layers=2,
        rms_norm_eps=1e-05,
        rope_theta=10000.0,
        rotary_dim=16,
        vocab_size=256,
        head_dim=16,
    )
    model = minimax.Model(config)
    mx.eval(model.parameters())
    build_prefixed = tmp_path / "build_prefixed"
    build_raw, offload_raw = tmp_path / "build_raw", tmp_path / "offload_raw"
    save_weights(build_prefixed, model)
    weights = {}
    for path in sorted(build_prefixed.glob("*.safetensors")):
        weights.update(mx.load(str(path)))
    # Invert LanguageModel.sanitize()'s w1/w2/w3 -> switch_mlp
    # stacking, to reconstruct MiniMax-M2's genuine raw (Mixtral-
    # style) upstream checkpoint from this already-canonical model.
    mapping = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
    raw_weights = {}
    for k, v in weights.items():
        handled = False
        for new_name, orig_name in mapping.items():
            suffix = f".block_sparse_moe.switch_mlp.{new_name}.weight"
            if k.startswith("language_model.") and suffix in k:
                layer_prefix = k[len("language_model.") :].split(".block_sparse_moe")[0]
                for e in range(v.shape[0]):
                    raw_weights[
                        f"{layer_prefix}.block_sparse_moe.experts.{e}.{orig_name}.weight"
                    ] = v[e]
                handled = True
                break
        if not handled:
            k2 = k[len("language_model.") :] if k.startswith("language_model.") else k
            raw_weights[k2] = v
    build_raw.mkdir()
    mx.save_safetensors(str(build_raw / "model.safetensors"), raw_weights)
    (build_raw / "config.json").write_text(json.dumps(dataclasses.asdict(config)))
    return model, build_raw, offload_raw


def test_repack_sanitizes_raw_mixtral_style_expert_naming(tmp_path):
    model, build_raw, offload_raw = _minimax_raw_build(tmp_path)
    repack(str(build_raw), str(offload_raw))
    index = json.loads((offload_raw / "offload_index.json").read_text())
    # Both layers must be sanitized together for the model's global layer-0 guard.
    assert index["layers"] == [0, 1]
    assert index["num_experts"] == 4
    prompt = mx.array([[1, 2, 3, 4, 5]])
    resident = model(prompt).logits
    mx.eval(resident)
    offloaded = load_model(offload_raw)
    assert getattr(offloaded, "moe_offload_store", None) is not None
    _assert_offload_parity(resident, offloaded(prompt).logits)


def test_repack_keeps_layerless_tensors_that_sanitize_to_layer_names(
    tmp_path, monkeypatch
):
    # Inkling 2 stores its attn_res queries as model.llm.attn_res.*.<i>, with
    # no layer index, and sanitize() renames them to per-layer names. They are
    # grouped under None, so they must not be mistaken for probe leaks.
    import mlx_vlm.moe_offload as moe_offload

    _, build_raw, offload_raw = _minimax_raw_build(tmp_path)
    raw = mx.load(str(build_raw / "model.safetensors"))
    for i in (0, 1):
        raw[f"model.extra_queries.{i}"] = mx.full((64,), float(i + 1))
    mx.save_safetensors(str(build_raw / "model.safetensors"), raw)

    real = moe_offload._get_language_sanitizer

    def fake_get_sanitizer(config):
        sanitize = real(config)

        def wrapped(weights):
            moved = {
                f"language_model.model.layers.{k.rsplit('.', 1)[1]}.extra_query": v
                for k, v in weights.items()
                if k.startswith("model.extra_queries.")
            }
            rest = {
                k: v
                for k, v in weights.items()
                if not k.startswith("model.extra_queries.")
            }
            return {**sanitize(rest), **moved}

        return wrapped

    monkeypatch.setattr(moe_offload, "_get_language_sanitizer", fake_get_sanitizer)
    repack(str(build_raw), str(offload_raw))
    weight_map = json.loads((offload_raw / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for i in (0, 1):
        name = f"language_model.model.layers.{i}.extra_query"
        assert name in weight_map
        value = mx.load(str(offload_raw / weight_map[name]))[name]
        assert mx.array_equal(value, mx.full((64,), float(i + 1)))


def test_repack_writes_native_sidecar_quantization(tmp_path, monkeypatch):
    import mlx_vlm.moe_offload as moe_offload

    _, build_raw, offload_raw = _minimax_raw_build(tmp_path)
    native = {
        "group_size": 16,
        "bits": 4,
        "mode": "nvfp4",
        "language_model.model.layers.1.mlp.switch_mlp.down_proj": {
            "group_size": 32,
            "bits": 8,
            "mode": "mxfp8",
        },
    }
    seen = []

    def fake_native(build, config):
        seen.append(build)
        return native

    monkeypatch.setattr(moe_offload, "_native_quantization", fake_native)
    repack(str(build_raw), str(offload_raw))
    assert seen == [str(build_raw)]
    config = json.loads((offload_raw / "config.json").read_text())
    assert config["quantization"] == native
    assert config["quantization_config"] == native


def _inkling2_sidecar(build):
    build.mkdir()
    (build / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "quant_method": "inkling2",
                "model": {
                    "parameter_groups": [
                        {
                            "weight_transform": "cast",
                            "tensors": ["model.llm.attn_res.attn_queries.0"],
                        },
                        {
                            "weight_transform": "nvfp4_nearest",
                            "tensors": [
                                "model.llm.layers.0.mlp.experts.w13_weight",
                                "model.llm.layers.0.mlp.experts.w2_weight",
                            ],
                        },
                        {
                            "weight_transform": "mxfp8_nearest",
                            "tensors": ["model.llm.layers.1.mlp.experts.w2_weight"],
                        },
                    ]
                },
            }
        )
    )


def test_native_quantization_resolves_inkling2_sidecar(tmp_path):
    from mlx_vlm.moe_offload import _native_quantization

    build = tmp_path / "build"
    _inkling2_sidecar(build)
    modelopt = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    config = {"model_type": "inkling2", "quantization_config": modelopt}
    quant = _native_quantization(str(build), config)
    nvfp4 = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    prefix = "language_model.model.layers"
    assert {k: quant[k] for k in ("group_size", "bits", "mode")} == nvfp4
    for projection in ("gate_proj", "up_proj", "down_proj"):
        assert quant[f"{prefix}.0.mlp.switch_mlp.{projection}"] == nvfp4
    assert quant[f"{prefix}.1.mlp.switch_mlp.down_proj"] == {
        "group_size": 32,
        "bits": 8,
        "mode": "mxfp8",
    }
    # Only a ModelOpt (or absent) root config defers to the sidecar, as in
    # load_model(); other quant methods and models without the hook do not.
    fp8 = {**config, "quantization_config": {"quant_method": "fp8"}}
    assert _native_quantization(str(build), fp8) is None
    no_hook = {**config, "model_type": "minimax_m2"}
    assert _native_quantization(str(build), no_hook) is None
    unregistered = {**config, "model_type": "unregistered_moe"}
    assert _native_quantization(str(build), unregistered) is None
    assert _native_quantization(str(tmp_path), config) is None


@pytest.mark.parametrize("with_native_sidecar", [False, True])
def test_repack_converted_inkling2_short_prefill(tmp_path, with_native_sidecar):
    from mlx_vlm.generate.ar import generate_step

    config = inkling2.ModelConfig(
        text_config=inkling2.TextConfig(
            hidden_size=64,
            intermediate_size=64,
            num_hidden_layers=2,
            vocab_size=128,
            unpadded_vocab_size=128,
            n_routed_experts=4,
            num_experts_per_tok=2,
            swa_num_attention_heads=2,
            swa_num_key_value_heads=1,
            swa_head_dim=32,
        ),
        vision_config=inkling2.VisionConfig(
            hidden_size=64, num_hidden_layers=0, projection_hidden_dim=64
        ),
    )
    if with_native_sidecar:
        _inkling2_sidecar(tmp_path / "build")
    build, offload = _build_and_repack(tmp_path, inkling2.Model(config), config)
    source_config = json.loads((build / "config.json").read_text())
    offload_config = json.loads((offload / "config.json").read_text())
    assert offload_config["quantization"] == source_config["quantization"]

    prompt = mx.array([[1, 2, 3, 4, 5]])

    def next_logprobs(path):
        model = load_model(path)
        _, logprobs = next(generate_step(prompt, model, None, None, max_tokens=1))
        return logprobs

    _assert_offload_parity(next_logprobs(build), next_logprobs(offload))


def test_repack_custom_model_with_sidecar(tmp_path):
    config = _deepseek_config()
    build, offload = tmp_path / "build", tmp_path / "offload"
    save_weights(build, deepseek_v3.Model(config))
    source_config = {
        **dataclasses.asdict(config),
        "model_type": "custom_moe",
        "model_file": "custom_model.py",
    }
    (build / "config.json").write_text(json.dumps(source_config))
    (build / "custom_model.py").write_text(
        "from mlx_vlm.models.deepseek_v3 import Model, ModelConfig\n"
    )
    (build / "hf_quant_config.json").write_text("{}")
    repack(str(build), str(offload))

    prompt = mx.array([[1, 2, 3]])
    resident = load_model(build, trust_remote_code=True)(prompt).logits
    offloaded = load_model(offload, trust_remote_code=True)(prompt).logits
    _assert_offload_parity(resident, offloaded)


def test_repack_rewrites_stale_source_weight_index(tmp_path):
    config = _deepseek_config()
    model = deepseek_v3.Model(config)
    mx.eval(model.parameters())
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda path, module: "switch_mlp" in path
        and hasattr(module, "to_quantized"),
    )
    mx.eval(model.parameters())
    build, offload = tmp_path / "build", tmp_path / "offload"
    save_weights(str(build), model)
    config_dict = dataclasses.asdict(config)
    config_dict["quantization"] = dict(group_size=32, bits=4, mode="affine")
    (build / "config.json").write_text(json.dumps(config_dict))

    index_path = build / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weights = {
        k: mx.array(v) for k, v in mx.load(str(build / "model.safetensors")).items()
    }
    mx.eval(list(weights.values()))
    sidecar_key = "language_model.model.embed_tokens.weight"
    assert sidecar_key in weights
    (build / "sidecar").mkdir()
    mx.save_safetensors(
        str(build / "sidecar" / "extra.safetensors"),
        {sidecar_key: weights[sidecar_key]},
    )
    mx.save_safetensors(
        str(build / "model.safetensors"),
        {k: v for k, v in weights.items() if k != sidecar_key},
    )
    index["weight_map"][sidecar_key] = "sidecar/extra.safetensors"
    index_path.write_text(json.dumps(index))

    repack(str(build), str(offload))
    assert (offload / "sidecar" / "extra.safetensors").exists()
    rewritten = json.loads((offload / "model.safetensors.index.json").read_text())
    shards = set(rewritten["weight_map"].values())
    assert shards and all(s.startswith("resident-") for s in shards)
    assert sidecar_key in rewritten["weight_map"]
    assert not any(
        "switch_mlp.gate_proj.weight" in k for k in rewritten["weight_map"]
    ), "routed experts must not be named in the resident index"

    prompt = mx.array([[1, 2, 3, 4, 5, 6]])
    resident = load_model(build)(prompt).logits
    mx.eval(resident)
    offloaded = load_model(offload)
    assert getattr(offloaded, "moe_offload_store", None) is not None
    _assert_offload_parity(resident, offloaded(prompt).logits)


_H, _I, _E, _K = 32, 64, 4, 2

# Every switch layer patch_model can swap, so a differently shaped one cannot
# reach the swap without a parity test. Keyed by what builds it.
_SWAPPABLE_BLOCKS = {
    "switch_glu": lambda: SwitchGLU(_H, _I, _E),
    "inkling": lambda: InklingSwitchGLU(_H, _I, _E),
    "hy_v4": lambda: FusedSwitchGLU(_H, _I, _E),
    "laguna": lambda: LagunaPackedSwitchGLU(_H, _I, _E),
    "minimax_m3_vl": lambda: MiniMaxPackedSwitchGLU(_H, _I, _E, MiniMaxSwiGLUOAI()),
    "diffusion_gemma": lambda: DiffusionGemmaExperts(
        diffusion_gemma.TextConfig(
            hidden_size=_H,
            moe_intermediate_size=_I,
            num_experts=_E,
            top_k_experts=_K,
        )
    ),
    "openai_privacy_filter": lambda: PrivacyFilterExperts(
        PrivacyFilterConfig(
            hidden_size=_H,
            intermediate_size=_I,
            num_local_experts=_E,
            num_experts_per_tok=_K,
        )
    ),
}


def _wrap_block(block):
    """A model exposing ``block`` at ``model.layers.0.experts``."""

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = block

    class InnerModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [Layer()]

    class BlockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = {"model_type": "switch_block_probe"}
            self.model_type = "switch_block_probe"
            self.model = InnerModel()

    return BlockModel()


@pytest.mark.parametrize("family", sorted(_SWAPPABLE_BLOCKS))
@pytest.mark.parametrize("tokens", [1, 5])
def test_every_swappable_block_matches_resident(tmp_path, family, tokens):
    model = _wrap_block(_SWAPPABLE_BLOCKS[family]())
    _, offload = _build_and_repack(
        tmp_path, model, model.config, quant_paths=("experts",)
    )
    x = mx.random.normal((tokens, _H)).astype(mx.bfloat16)
    indices = mx.random.randint(0, _E, (tokens, _K)).astype(mx.uint32)
    mx.eval(x, indices)
    resident = model.model.layers[0].experts(x, indices)
    mx.eval(resident)

    store = patch_model(model, str(offload))
    assert store.swapped == 1
    _assert_offload_parity(resident, model.model.layers[0].experts(x, indices))


@pytest.mark.parametrize(
    "mode", ["affine", "nvfp4", None], ids=["affine", "nvfp4", "dense"]
)
@pytest.mark.parametrize("shape", [(1, 8), (8, 3), (1, 31), (1, 32), (96,), (1, 512)])
def test_switch_glu_prefill_is_bit_exact(tmp_path, shape, mode):
    # Prefill has to pick the same gather kernel as SwitchGLU or the KV cache
    # drifts. With quantized experts (1, 31) stays just below four routes per
    # expert, so the resident call computes row by row; the larger shapes take
    # the sorted kernel. Unquantized gather_mm sorts from 64 routes on. (1, 8)
    # and (8, 3) are decode blocks, which SwitchGLU computes per position.
    mx.random.seed(61)
    hidden, inter, experts, top_k = 256, 128, 64, 8
    model = _wrap_block(SwitchGLU(hidden, inter, experts))
    # Real checkpoints carry BF16 scales; FP32 ones add a separate cast gap.
    # The resident CPU gather_mm requires FP32. Dense BF16 offload on CPU
    # has a matmul reference in test_dense_bfloat16_experts_still_run_on_cpu.
    dtype = (
        mx.float32 if mode is None and mx.default_device() == mx.cpu else mx.bfloat16
    )
    model.set_dtype(dtype)
    _, offload = _build_and_repack(
        tmp_path,
        model,
        model.config,
        quant_paths=("experts",) if mode else (),
        mode=mode or "affine",
    )
    model.eval()
    tokens = math.prod(shape)
    x = mx.random.normal((*shape, hidden)).astype(dtype)
    # Real routers are skewed: a few experts take many routes, most take few.
    rng = np.random.default_rng(61)
    weights = 1.0 / np.arange(1, experts + 1) ** 1.1
    weights = weights[rng.permutation(experts)] / weights.sum()
    indices = mx.array(
        np.stack(
            [
                rng.choice(experts, top_k, replace=False, p=weights)
                for _ in range(tokens)
            ]
        ),
        dtype=mx.uint32,
    )
    indices = indices.reshape(*shape, top_k)
    mx.eval(x, indices)
    resident = model.model.layers[0].experts(x, indices)
    mx.eval(resident)

    patch_model(model, str(offload))
    model.eval()
    offloaded = model.model.layers[0].experts(x, indices)
    mx.eval(offloaded)
    assert mx.array_equal(resident, offloaded).item()


@pytest.mark.parametrize(
    "family,shape,quant_paths,sorted_mm,sorted_qmm",
    [
        ("switch", (8, 8), ("experts",), None, False),
        ("switch", (32, 3), ("experts",), None, True),
        ("switch", (1, 31), ("gate_proj", "up_proj"), True, False),
        ("switch", (1, 31), ("down_proj",), True, False),
        ("laguna", (8, 8), ("experts",), None, True),
        ("inkling", (8, 8), ("experts",), None, True),
        ("minimax", (1, 5), (), True, None),
    ],
)
def test_offload_matches_resident_routing_policy(
    tmp_path, family, shape, quant_paths, sorted_mm, sorted_qmm
):
    mx.random.seed(61)
    hidden, inter, experts, k = 256, 128, 64, 8
    if family == "minimax":
        block = MiniMaxPackedSwitchGLU(hidden, inter, experts, MiniMaxSwiGLUOAI())
    elif family == "inkling":
        block = InklingSwitchGLU(hidden, inter, experts)
        block.gate_scale = mx.linspace(0.5, 1.5, experts)
    elif family == "laguna":
        block = LagunaPackedSwitchGLU(hidden, inter, experts)
    else:
        block = SwitchGLU(hidden, inter, experts)
    model = _wrap_block(block)
    dense = quant_paths != ("experts",)
    dtype = mx.float32 if dense and mx.default_device() == mx.cpu else mx.bfloat16
    model.set_dtype(dtype)
    _, offload = _build_and_repack(
        tmp_path, model, model.config, quant_paths=quant_paths, mode="nvfp4"
    )
    model.eval()
    rng = np.random.default_rng(61)
    indices = mx.array(
        np.stack(
            [rng.choice(experts, k, replace=False) for _ in range(math.prod(shape))]
        ),
        dtype=mx.uint32,
    ).reshape(*shape, k)
    x = mx.random.normal((*shape, hidden)).astype(dtype)
    expected = block(x, indices)
    mx.eval(expected)

    store = patch_model(model, str(offload))
    offloaded = model.model.layers[0].experts
    with (
        patch.object(store, "get_all", wraps=store.get_all) as bulk,
        patch.object(store, "get_many", wraps=store.get_many) as selective,
        patch.object(mx, "gather_mm", wraps=mx.gather_mm) as mm,
        patch.object(mx, "gather_qmm", wraps=mx.gather_qmm) as qmm,
    ):
        actual = offloaded(x, indices)
    assert bulk.call_count + selective.call_count == 1
    for gather, expected_sort in ((mm, sorted_mm), (qmm, sorted_qmm)):
        flags = {call.kwargs["sorted_indices"] for call in gather.call_args_list}
        assert flags == (set() if expected_sort is None else {expected_sort})
    assert mx.array_equal(actual, expected).item()


def test_short_decode_keeps_selective_expert_cache(tmp_path):
    model = _wrap_block(SwitchGLU(32, 32, 128))
    _, offload = _build_and_repack(
        tmp_path, model, model.config, quant_paths=("experts",)
    )
    model.eval()
    store = patch_model(model, str(offload), expert_cache_gb=0.01)
    block = model.model.layers[0].experts
    # Each position touches half the experts. The full block touches all 128.
    indices = mx.arange(128).reshape(2, 8, 8).transpose(1, 0, 2)
    x = mx.ones((8, 2, 32))
    mx.eval(block(x, indices))
    mx.eval(block(x, indices))
    assert store.stats()["misses"] == 128
    assert store.stats()["hits"] == 128


def test_offload_handles_empty_inputs_and_last_uint8_expert(tmp_path):
    experts, k, hidden = 256, 8, 64
    model = _wrap_block(SwitchGLU(hidden, hidden, experts))
    model.set_dtype(mx.bfloat16)
    _, offload = _build_and_repack(
        tmp_path, model, model.config, quant_paths=("experts",)
    )
    model.eval()
    x = mx.random.normal((1, 128, hidden)).astype(mx.bfloat16)
    indices = (mx.arange(128 * k) % experts).astype(mx.uint8).reshape(1, 128, k)
    expected = model.model.layers[0].experts(x, indices)
    mx.eval(expected)
    store = patch_model(model, str(offload))
    block = model.model.layers[0].experts
    assert mx.array_equal(block(x, indices), expected).item()
    with patch.object(store, "get_many") as fetch:
        empty = block(x[:, :0], indices[:, :0])
    fetch.assert_not_called()
    assert empty.shape == (1, 0, k, hidden)
    assert empty.dtype == x.dtype


@pytest.mark.parametrize("mode", ["affine", "nvfp4"])
def test_sorted_qmm_with_partial_input_tile(tmp_path, mode):
    mx.random.seed(1)
    # Use the row-wise path as an independent reference for a partial Metal tile.
    experts, k, width = 16, 4, 32
    block = SwitchGLU(width, width, experts)
    model = _wrap_block(block)
    model.set_dtype(mx.bfloat16)
    _, offload = _build_and_repack(
        tmp_path, model, model.config, quant_paths=("experts",), mode=mode
    )
    model.eval()
    x = mx.random.normal((1, 64, width)).astype(mx.bfloat16)
    indices = (mx.arange(64 * k) % experts).reshape(1, 64, k)
    expected = mx.concatenate(
        [block(x[:, i : i + 1], indices[:, i : i + 1]) for i in range(64)], axis=1
    )
    mx.eval(expected)
    patch_model(model, str(offload))
    with patch.object(mx, "gather_qmm", wraps=mx.gather_qmm) as qmm:
        actual = model.model.layers[0].experts(x, indices)
    if mx.metal.is_available() and mx.default_device() == mx.gpu:
        assert {call.args[0].shape[-1] for call in qmm.call_args_list} == {64}
    _assert_offload_parity(expected, actual)


@pytest.mark.parametrize("shape", [(1, 1), (2, 9)])
def test_nontrivial_expert_scales_preserve_bfloat16(tmp_path, shape, offload_device):
    mx.random.seed(53)
    block = InklingSwitchGLU(64, 128, 16, bias=True)
    for projection in (block.gate_proj, block.up_proj, block.down_proj):
        projection.bias = mx.random.normal(projection.bias.shape) * 0.1
    block.set_dtype(mx.bfloat16)
    block.gate_scale = mx.linspace(0.17, 1.7, 16)
    block.out_scale = mx.linspace(0.23, 1.2, 16)
    model = _wrap_block(block)
    _, offload = _build_and_repack(
        tmp_path, model, model.config, quant_paths=("experts",)
    )
    x = mx.random.normal((*shape, 64)).astype(mx.bfloat16)
    # Repeated routes, multiple batch axes, and more than eight unique experts.
    base = mx.arange(shape[0] * shape[1]).reshape(*shape, 1)
    indices = ((base + mx.array([0, 0, 5, 11])) % 16).astype(mx.uint32)
    resident = block(x, indices)
    mx.eval(resident)
    patch_model(model, str(offload), expert_cache_gb=1e-9)
    for _ in range(2):
        _assert_offload_parity(resident, model.model.layers[0].experts(x, indices))


@pytest.mark.parametrize("tokens", [1, 9])
def test_dense_bfloat16_experts_still_run_on_cpu(tmp_path, tokens):
    with mx.stream(mx.cpu):
        mx.random.seed(53)
        block = SwitchGLU(64, 128, 16)
        block.set_dtype(mx.bfloat16)
        model = _wrap_block(block)
        x = mx.random.normal((tokens, 64)).astype(mx.bfloat16)
        indices = (mx.arange(tokens * 2).reshape(tokens, 2) % 16).astype(mx.uint32)
        # CPU gather_mm cannot evaluate BF16. Use the original dense matmuls
        # as the reference, which supported CPU offloading before batching.
        expected = []
        for token, experts in enumerate(indices.tolist()):
            routed = []
            for expert in experts:
                gate = x[token : token + 1] @ block.gate_proj.weight[expert].T
                up = x[token : token + 1] @ block.up_proj.weight[expert].T
                routed.append(
                    block.activation(up, gate) @ block.down_proj.weight[expert].T
                )
            expected.append(mx.concatenate(routed))
        expected = mx.stack(expected)
        mx.eval(expected)
        build, offload = tmp_path / "build", tmp_path / "offload"
        save_weights(str(build), model)
        (build / "config.json").write_text(json.dumps(model.config))
        repack(str(build), str(offload))
        patch_model(model, str(offload), expert_cache_gb=1e-9)
        for _ in range(2):
            actual = model.model.layers[0].experts(x, indices)
            assert actual.dtype == mx.bfloat16
            _assert_offload_parity(expected, actual)


def test_patch_model_refuses_a_layer_that_declares_no_gating(tmp_path):
    model = _wrap_block(SwitchGLU(_H, _I, _E))
    _, offload = _build_and_repack(
        tmp_path, model, model.config, quant_paths=("experts",)
    )
    del model.model.layers[0].experts.activation
    with pytest.raises(ValueError, match="(?i)activation"):
        patch_model(model, str(offload))


def test_diffusion_gemma_layer_applies_router_weights():
    """The block returns [..., K, D]; its caller must still weight and sum."""
    config = diffusion_gemma.TextConfig(
        hidden_size=_H,
        moe_intermediate_size=_I,
        num_experts=_E,
        top_k_experts=_K,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        intermediate_size=_I,
        vocab_size=128,
    )
    layer = DiffusionGemmaLayer(config, 0)
    mx.eval(layer.parameters())
    x = mx.random.normal((1, 4, _H))
    mx.eval(x)

    indices = mx.zeros((4, _K), dtype=mx.uint32)
    base = mx.full((4, _K), 0.25)

    def run(weights):
        layer.router = lambda _flat: (indices, weights)
        out = layer(x)
        mx.eval(out)
        return out

    once, twice = run(base), run(base * 2.0)
    # Doubling the router weights must change the layer's output; if the
    # combine were dropped, the expert branch would ignore them entirely.
    assert float(mx.abs(once - twice).max()) > 1e-4
