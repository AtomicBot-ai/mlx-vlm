"""Attention, rotary embeddings, weight quantization, and format conversion."""

from __future__ import annotations

import copy
import importlib
import json
import shutil
import stat
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

import mlx_vlm.models.rope_utils as rope_utils
from mlx_vlm.convert import _preserve_existing_deepseek_v4_quantization
from mlx_vlm.fp8 import _dequantize_fp8_weight, _quantize_fp8_weight
from mlx_vlm.models.cache import KVCache
from mlx_vlm.models.kernels import grid_sample
from mlx_vlm.models.mla import max_absorbed_queries
from mlx_vlm.models.paddleocr_vl.config import VisionConfig
from mlx_vlm.models.paddleocr_vl.vision import Attention, VisionModel
from mlx_vlm.models.qwen3_5 import language as lang
from mlx_vlm.models.qwen4_exp.ple_storage import (
    QuantizedMMapNGramEmbedding,
    build_quantized_ple_manifest,
    materialize_interleaved_ple_store,
    prepare_external_ple_model,
)
from mlx_vlm.models.rfdetr.config import DINOv2Config
from mlx_vlm.models.rfdetr.vision import DINOv2Attention
from mlx_vlm.models.rope_utils import (
    EagerRoPE,
    MRoPERotaryEmbedding,
    ProportionalRoPE,
    YarnRoPE,
    apply_mrope_frequency_layout,
    apply_multimodal_rotary_pos_emb,
    compute_mrope_frequencies,
    initialize_rope,
    mrope_position_selector,
)
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
from mlx_vlm.quant_utils import dequantize_model
from mlx_vlm.quantization.checkpoint import (
    _transform_compressed_tensors_weights,
    _transform_modelopt_nvfp4_weights,
)
from mlx_vlm.quantization.nvfp4 import (
    ScaledQuantizedLinear,
    ScaledQuantizedSwitchLinear,
    replace_scaled_quantized_linears,
)
from mlx_vlm.quantization.one_bit import (
    OneBitEmbedding,
    OneBitLinear,
    dequantize_one_bit,
    one_bit_quantized_matmul,
    replace_one_bit_modules,
)
from mlx_vlm.utils import get_model_and_args, load_model

prism = importlib.import_module("mlx_vlm.models.prism_hadamard_qwen35")
prism_ops = importlib.import_module(
    "mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35"
)
qwen35 = importlib.import_module("mlx_vlm.models.qwen3_5")


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("batch,channels", [(1, 128), (2, 7)])
@pytest.mark.parametrize("width", [2, 3, 4, 5])
@pytest.mark.parametrize("length", [2, 4, 8])
def test_short_conv_block_matches_stateful_decode(
    dtype, batch, channels, width, length
):
    from mlx_vlm.models.fast_ops import short_conv_block
    from mlx_vlm.models.kimi_k3.language import ShortConv1d

    if not mx.metal.is_available():
        pytest.skip("Metal short-block kernel")
    mx.random.seed(2131)
    conv = ShortConv1d(channels, width)
    conv.conv.weight = conv.conv.weight.astype(dtype)
    conv.eval()
    expected_state = mx.random.normal((batch, width - 1, channels)).astype(dtype)
    actual_state = expected_state
    for step in range(3):
        if step == 1:
            conv.conv.weight = -conv.conv.weight
        inputs = mx.random.normal((batch, length * 2, channels)).astype(dtype)[:, ::2]
        expected = []
        for t in range(length):
            value, expected_state = conv(
                mx.contiguous(inputs[:, t : t + 1]), expected_state, None, None
            )
            expected.append(value)
        actual, actual_state = short_conv_block(inputs, actual_state, conv.conv.weight)
        assert mx.array_equal(actual, mx.concatenate(expected, axis=1)).item()
        assert mx.array_equal(actual_state, expected_state).item()


@pytest.mark.parametrize("state_size", [8, 48, 64])
def test_ssm_decode_step_matches_reference_for_any_state_size(state_size):
    from mlx_vlm.models.ssm import ssm_attn, ssm_update

    mx.random.seed(7)
    batch, heads, head_dim, groups = 2, 4, 16, 2
    hidden_states = mx.random.normal((batch, 1, heads, head_dim))
    A_log = mx.random.normal((heads,))
    B = mx.random.normal((batch, 1, groups, state_size))
    C = mx.random.normal((batch, 1, groups, state_size))
    D = mx.random.normal((heads,))
    dt = mx.random.normal((batch, 1, heads))
    dt_bias = mx.random.normal((heads,))
    state = mx.random.normal((batch, heads, head_dim, state_size))
    args = (hidden_states, A_log, B, C, D, dt, dt_bias, state, (0.0, float("inf")))

    # A single decode step with a cached state may take the Metal kernel.
    output, new_state = ssm_update(*args)
    expected_output, expected_state = ssm_attn(*args)
    np.testing.assert_allclose(
        np.array(output), np.array(expected_output), atol=1e-4, rtol=1e-4
    )
    np.testing.assert_allclose(
        np.array(new_state), np.array(expected_state), atol=1e-4, rtol=1e-4
    )


def test_mimo_v2_unfuses_tensor_parallel_qkv_shards():
    module = importlib.import_module("mlx_vlm.models.mimo_v2")
    text = module.TextConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=12,
        num_key_value_heads=4,
        head_dim=32,
        v_head_dim=32,
        swa_num_attention_heads=12,
        swa_num_key_value_heads=4,
        swa_head_dim=32,
        swa_v_head_dim=32,
        partial_rotary_factor=0.5,
        hybrid_layer_pattern=[0, 1],
        moe_layer_freq=[0, 0],
        n_routed_experts=4,
        num_experts_per_tok=2,
        vocab_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
    )
    language = module.language.LanguageModel(text)
    sections = (("q", 96), ("k", 32), ("v", 32))
    tags = {}
    rows = []
    for rank in range(4):
        for name, count in sections:
            tag = 56 + 4 * rank + {"q": 0, "k": 1, "v": 2}[name]
            tags[name, rank] = tag
            rows.append(mx.full((count, text.hidden_size), tag, dtype=mx.uint8))

    out = language._unfuse_qkv(
        {
            "model.layers.0.self_attn.qkv_proj.weight": mx.concatenate(rows),
            "model.layers.0.self_attn.qkv_proj.weight_scale_inv": mx.ones((8, 1)),
        }
    )

    assert not any("qkv_proj" in key for key in out)
    for projection, rows_per_shard in (
        ("q_proj", 96),
        ("k_proj", 32),
        ("v_proj", 32),
    ):
        weight = out[f"model.layers.0.self_attn.{projection}.weight"]
        assert weight.shape[0] == rows_per_shard * 4
        for rank in range(4):
            block = weight[rank * rows_per_shard : (rank + 1) * rows_per_shard]
            expected = mx.from_fp8(
                mx.full((1, 1), tags[projection[0], rank], dtype=mx.uint8),
                dtype=mx.float32,
            )
            assert mx.allclose(block.astype(mx.float32), expected.astype(mx.float32))


def test_mimo_v2_batched_vision_attention_matches_independent_sequences():
    from mlx_vlm.models.mimo_v2.config import VisionConfig
    from mlx_vlm.models.mimo_v2.vision import VisionAttention

    attention = VisionAttention(
        VisionConfig(
            hidden_size=64,
            num_heads=4,
            num_key_value_heads=2,
            qk_channels=16,
        ),
        use_sinks=True,
        window_size=4,
    )
    q = mx.random.normal((3, 8, 4, 16))
    k = mx.random.normal((3, 8, 2, 16))
    v = mx.random.normal((3, 8, 2, 16))

    batched = attention._attend(q, k, v, full_attn=False)
    independent = mx.concatenate(
        [
            attention._attend(q[i : i + 1], k[i : i + 1], v[i : i + 1], False)
            for i in range(3)
        ],
        axis=0,
    )

    assert mx.allclose(batched, independent)


class TestBailingHybridOps(unittest.TestCase):
    def make_model(self):
        from mlx_vlm.models.bailing_hybrid import Model, ModelConfig
        from mlx_vlm.tests.test_models import DATA

        config = ModelConfig.from_dict(copy.deepcopy(DATA["dense"]["bailing_hybrid"]))
        mx.random.seed(17)
        model = Model(config)
        model.eval()
        return model

    def test_grouped_router_with_negative_corrected_scores(self):
        model = self.make_model()
        gate = model.layers[1].mlp.gate
        gate.weight = mx.random.normal(gate.weight.shape) * 0.1
        gate.expert_bias = mx.array([-2.0, -2.1, -2.2, -2.3, -3.0, -3.1, -3.2, -3.3])
        x = mx.random.normal((2, 3, 64))
        indices, weights = gate(x)
        scores = 1 / (1 + np.exp(-np.asarray(x) @ np.asarray(gate.weight).T))
        corrected = scores + np.asarray(gate.expert_bias)
        grouped = corrected.reshape(2, 3, 2, 4)
        groups = np.argsort(np.sort(grouped, axis=-1)[..., -2:].sum(-1), axis=-1)[
            ..., -1
        ]
        selected = np.where(np.arange(2) == groups[..., None], True, False)
        corrected = np.where(selected[..., None], grouped, -np.inf).reshape(2, 3, 8)
        expected_indices = np.argsort(corrected, axis=-1)[..., -2:]
        np.testing.assert_array_equal(
            np.sort(indices, axis=-1), np.sort(expected_indices, axis=-1)
        )
        expected_weights = np.take_along_axis(scores, np.asarray(indices), axis=-1)
        expected_weights *= 2.5 / expected_weights.sum(-1, keepdims=True)
        np.testing.assert_allclose(weights, expected_weights, atol=1e-6)

    def test_kda_against_numpy_recurrence(self):
        model = self.make_model()
        attn = model.layers[0].attention
        x = mx.random.normal((1, 5, 64))
        attn.A_log = mx.random.uniform(-1, 1, (2,))
        attn.dt_bias = mx.random.uniform(-1, 1, (64,))
        qkv = []
        for name in ("q", "k", "v"):
            projected = np.asarray(getattr(attn, f"{name}_proj")(x)).astype(np.float64)
            weights = np.asarray(getattr(attn, f"{name}_conv1d").conv.weight)[..., 0]
            padded = np.pad(projected, ((0, 0), (3, 0), (0, 0)))
            y = sum(padded[:, j : j + 5] * weights[:, j] for j in range(4))
            qkv.append((y / (1 + np.exp(-y))).reshape(1, 5, 2, 32))
        q, k, v = qkv
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(32)
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
        a = np.asarray(attn.f_proj(x)).reshape(1, 5, 2, 32).astype(np.float64)
        a = np.exp(np.asarray(attn.A_log))[None, None, :, None] * (
            a + np.asarray(attn.dt_bias).reshape(2, 32)
        )
        decay = np.exp(-5 / (1 + np.exp(-a)))
        beta = 1 / (1 + np.exp(-np.asarray(attn.b_proj(x))))
        state = np.zeros((1, 2, 32, 32), dtype=np.float64)
        outputs = []
        for t in range(5):
            state *= decay[:, t, :, :, None]
            residual = v[:, t] - np.einsum("bhkv,bhk->bhv", state, k[:, t])
            state += np.einsum("bhk,bhv->bhkv", k[:, t], residual * beta[:, t, :, None])
            outputs.append(np.einsum("bhkv,bhk->bhv", state, q[:, t]))
        out = np.stack(outputs, axis=1)
        out = out / np.sqrt((out * out).mean(-1, keepdims=True) + 1e-6)
        out *= np.asarray(attn.o_norm.weight)
        gate = 1 / (1 + np.exp(-np.asarray(attn.g_proj(x))))
        expected = (out.reshape(1, 5, 64) * gate) @ np.asarray(attn.o_proj.weight).T
        actual = attn(x)
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        attn.train()  # Exercise the portable operations fallback as well.
        np.testing.assert_allclose(attn(x), expected, atol=2e-5, rtol=2e-5)

    def test_mla_against_expanded_attention(self):
        model = self.make_model()
        attn = model.layers[1].attention
        x = mx.random.normal((1, 5, 64))
        q = (
            attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(x)))
            .reshape(1, 5, 2, 48)
            .transpose(0, 2, 1, 3)
        )
        latent, k_rot = mx.split(attn.kv_a_proj_with_mqa(x), [32], axis=-1)
        latent = attn.kv_a_layernorm(latent)
        # Explicit per-head K/V expansion, independent of absorbed decode.
        keys = np.einsum(
            "btl,hlk->bhtk", np.asarray(latent), np.asarray(attn.embed_q.weight)
        )
        values = np.einsum(
            "btl,hvl->bhtv", np.asarray(latent), np.asarray(attn.unembed_out.weight)
        )
        q_rot = np.asarray(attn.rope(q[..., 32:]))
        k_rot = np.asarray(attn.rope(k_rot[:, None]))
        queries = np.concatenate([np.asarray(q[..., :32]), q_rot], -1)
        keys = np.concatenate([keys, np.broadcast_to(k_rot, (1, 2, 5, 16))], -1)
        scores = queries @ keys.swapaxes(-1, -2) / np.sqrt(48)
        scores = np.where(np.tril(np.ones((5, 5), dtype=bool)), scores, -np.inf)
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        out = (probs @ values).transpose(0, 2, 1, 3)
        gate = 1 / (1 + np.exp(-np.asarray(attn.g_proj(x))))
        expected = (out * gate[..., None]).reshape(1, 5, 64) @ np.asarray(
            attn.dense.weight
        ).T
        mask = mx.array(np.tril(np.ones((5, 5), dtype=bool)))
        np.testing.assert_allclose(attn(x, mask), expected, atol=2e-5, rtol=2e-5)


# Attention kernels

# Dims chosen only to steer the gate; they do not affect the attention maths.
FORCE_MATERIALIZED = (1, 1, 1)  # threshold 1
FORCE_ABSORBED = (512, 511, 511)  # threshold ~261k


def _dense_attentions():
    """Every MLA attention whose __call__ is (x, mask, cache)."""
    from mlx_vlm.models.deepseek_v3.config import ModelConfig as DSV3Config
    from mlx_vlm.models.deepseek_v3.language import DeepseekV3Attention
    from mlx_vlm.models.glm4_moe_lite.config import ModelConfig as GlmConfig
    from mlx_vlm.models.glm4_moe_lite.language import Glm4MoeLiteAttention

    common = dict(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
    )
    yield "deepseek_v3", DeepseekV3Attention(
        DSV3Config(model_type="deepseek_v3", **common)
    )
    yield "glm4_moe_lite", Glm4MoeLiteAttention(
        GlmConfig(model_type="glm4_moe_lite", **common)
    )


class TestMaxAbsorbedQueries(unittest.TestCase):
    def test_degenerate_dims_keep_the_decode_path(self):
        assert max_absorbed_queries(64, 128, 128) == 1
        assert max_absorbed_queries(1, 1, 1) >= 1


class TestGateWiring(unittest.TestCase):
    """Run the real __call__ and force each branch, so the gates are executed."""

    def _both_branches(self, attn, L, cache_len):
        mx.random.seed(0)
        outs = []
        for dims in (FORCE_MATERIALIZED, FORCE_ABSORBED):
            mx.random.seed(0)
            x = mx.random.normal((1, L, 256))
            cache = KVCache()
            if cache_len:
                warm = mx.random.normal((1, L, 256))
                mx.random.seed(0)
                attn._absorbed_dims = dims
                attn(warm, cache=cache)
            attn._absorbed_dims = dims
            outs.append(attn(x, cache=cache))
        mx.eval(outs)
        return outs

    def test_branches_agree_through_call(self):
        for name, attn in _dense_attentions():
            mx.eval(attn.parameters())
            with self.subTest(model=name):
                materialized, absorbed = self._both_branches(attn, L=4, cache_len=8)
                assert mx.allclose(
                    materialized, absorbed, atol=0.0001, rtol=0.0001
                ), f"{name}: absorbed and materialized disagree through __call__"


class TestGatePairing(unittest.TestCase):
    """The two gates must never disagree: one boolean drives both."""

    MODELS = [
        "deepseek_v3",
        "deepseek_v32",
        "kimi_k3",
        "kimi_linear",
        "longcat_flash",
        "longcat_flash_sparse",
        "glm4_moe_lite",
        "glm_moe_dsa",
        "youtu_vl",
    ]

    def test_one_boolean_two_uses(self):
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1] / "models"
        for m in self.MODELS:
            src = (root / m / "language.py").read_text()
            with self.subTest(model=m):
                assert (
                    src.count("absorbed = L == 1 or L <= max_absorbed_queries(") == 1
                ), f"{m}: expected exactly one gate decision"
                assert (
                    src.count("if absorbed:") == 2
                ), f"{m}: expected both gates to use it"


class TestIndexerGateUnchanged(unittest.TestCase):
    """The sparse top-k gather stays at L == 1.

    It selects with ``topk_indices[:, :, 0, :]``, the first query's top-k, so
    widening it would apply one query's selection to all of them.
    """

    SPARSE = ["deepseek_v32", "longcat_flash_sparse", "glm_moe_dsa"]

    def test_first_query_gather_is_still_gated_on_one_query(self):
        import pathlib
        import re

        root = pathlib.Path(__file__).resolve().parents[1] / "models"
        gate = re.compile(
            r"if L == 1:\s*\n\s*(?:clamped = mx\.clip\(topk_indices|idx = topk_indices)"
        )
        for m in self.SPARSE:
            src = (root / m / "language.py").read_text()
            with self.subTest(model=m):
                self.assertRegex(
                    src,
                    gate,
                    f"{m}: the first-query top-k gather is no longer gated on L == 1",
                )


# Ragged decode launch fallbacks

# Qwen3.5-4B text config, whose head_dim=256 is what makes the pass-2 pipeline
# expensive enough to lose threads on an affected GPU.
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 4, 256
PADS = [0, 8]  # two rows with different left padding -> a ragged batch
SCALE = HEAD_DIM**-0.5

# bf16 inputs, so the one-pass and two-pass accumulation orders differ in the
# last couple of mantissa bits.
TOLERANCE = 5e-3

REJECTION = ValueError(
    "Thread group size (1024) is greater than  the maximum allowed threads per "
    "threadgroup (896)."
)

_RAGGED_SDPA_ONLY = pytest.mark.skipif(
    not mx.metal.is_available(), reason="ragged decode is a Metal-only fast path"
)


@pytest.fixture
def clear_launchability_cache():
    """The cache is process-global; keep verdicts from leaking between tests."""
    lang._QWEN3_5_SDPA_LAUNCHABLE.clear()
    yield
    lang._QWEN3_5_SDPA_LAUNCHABLE.clear()


def two_pass_kv_len():
    """Smallest KV length where every row of the batch takes the two-pass plan.

    The planner's threshold depends on the GPU architecture, so probe it instead
    of hardcoding a length that only works on some parts.
    """
    for kv_len in (2048, 8192, 65536):
        plans = {
            lang._qwen3_5_sdpa_vector_plan(kv_len - pad, Q_HEADS, KV_HEADS)
            for pad in PADS
        }
        if len(plans) == 1 and next(iter(plans))[0] == "two_pass":
            return kv_len
    return None


def inputs(kv_len):
    mx.random.seed(0)
    batch = len(PADS)
    queries = mx.random.normal((batch, Q_HEADS, 1, HEAD_DIM)).astype(mx.bfloat16)
    keys = mx.random.normal((batch, KV_HEADS, kv_len, HEAD_DIM)).astype(mx.bfloat16)
    values = mx.random.normal((batch, KV_HEADS, kv_len, HEAD_DIM)).astype(mx.bfloat16)
    return queries, keys, values


def reference(queries, keys, values):
    """The portable per-pad-group path the caller uses when the fast path declines."""
    rows = [
        mx.fast.scaled_dot_product_attention(
            queries[i : i + 1],
            keys[i : i + 1, :, pad:],
            values[i : i + 1, :, pad:],
            scale=SCALE,
        )
        for i, pad in enumerate(PADS)
    ]
    return mx.concatenate(rows, axis=0)


def max_abs_diff(a, b):
    mx.eval(a, b)
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


def reject(monkeypatch, factory_name, launches):
    """Replace a kernel factory so its launches raise the way Metal does."""

    def factory(*args, **kwargs):
        def launch(**launch_kwargs):
            launches.append(factory_name)
            raise REJECTION

        return launch

    monkeypatch.setattr(lang, factory_name, factory)


@_RAGGED_SDPA_ONLY
@pytest.mark.usefixtures("clear_launchability_cache")
def test_rejected_two_pass_degrades_to_one_pass(monkeypatch, two_pass_inputs):
    queries, keys, values = two_pass_inputs
    reject(monkeypatch, "_qwen3_5_ragged_sdpa_two_pass_2_kernel", [])

    out = lang._qwen3_5_ragged_decode_attention(queries, keys, values, PADS, SCALE)

    assert out is not None, "should fall back to the one-pass kernel, not decline"
    assert out.shape == (len(PADS), Q_HEADS, 1, HEAD_DIM)
    assert max_abs_diff(out, reference(queries, keys, values)) < TOLERANCE


@_RAGGED_SDPA_ONLY
@pytest.mark.usefixtures("clear_launchability_cache")
def test_rejection_is_probed_once(monkeypatch, two_pass_inputs):
    queries, keys, values = two_pass_inputs
    launches = []
    reject(monkeypatch, "_qwen3_5_ragged_sdpa_two_pass_2_kernel", launches)

    for _ in range(3):
        assert (
            lang._qwen3_5_ragged_decode_attention(queries, keys, values, PADS, SCALE)
            is not None
        )

    assert launches == [
        "_qwen3_5_ragged_sdpa_two_pass_2_kernel"
    ], "a rejected pipeline must be probed once and remembered, not retried per call"


@_RAGGED_SDPA_ONLY
@pytest.mark.usefixtures("clear_launchability_cache")
@pytest.mark.parametrize("kv_len", [512, 2048])
def test_launchable_pipelines_are_untouched(kv_len):
    queries, keys, values = inputs(kv_len)

    out = lang._qwen3_5_ragged_decode_attention(queries, keys, values, PADS, SCALE)

    if out is None:
        pytest.skip("this GPU declines the fast path for this shape")
    # Whichever kernel this GPU ends up on -- one-pass, two-pass, or one-pass
    # after a real rejection of the two-pass reduction -- the answer must match.
    assert max_abs_diff(out, reference(queries, keys, values)) < TOLERANCE
    assert lang._QWEN3_5_SDPA_LAUNCHABLE, "the dispatch should record what it probed"


def strided_kv_views(batch, kv_len, layout):
    """bf16 K/V of shape (batch, KV_HEADS, kv_len, HEAD_DIM) in a given layout."""

    def normal(shape):
        return mx.random.normal(shape).astype(mx.bfloat16)

    n, h, d = kv_len, KV_HEADS, HEAD_DIM
    if layout == "contiguous":
        keys, values = normal((batch, h, n, d)), normal((batch, h, n, d))
    elif layout == "cache_slice":
        # BatchKVCache returns a slice of a larger buffer along the sequence axis.
        keys = normal((batch, h, n + 13, d))[:, :, :n]
        values = normal((batch, h, n + 13, d))[:, :, :n]
    elif layout == "transposed":
        # Contiguous along the head dim, but the row stride is not HEAD_DIM.
        keys = normal((batch, n, h, d)).transpose(0, 2, 1, 3)
        values = normal((batch, n, h, d)).transpose(0, 2, 1, 3)
    else:
        # "head_dim_strided": not contiguous along the head dim either.
        keys = normal((batch, h, d, n)).swapaxes(2, 3)
        values = normal((batch, h, d, n)).swapaxes(2, 3)
    return keys, values


@_RAGGED_SDPA_ONLY
@pytest.mark.usefixtures("clear_launchability_cache")
@pytest.mark.parametrize("pads", [[0, 1], [0, 1, 2, 1]])
@pytest.mark.parametrize("plan", ["one_pass", "two_pass"])
@pytest.mark.parametrize(
    "layout", ["contiguous", "cache_slice", "transposed", "head_dim_strided"]
)
def test_ragged_decode_strided_kv_matches_contiguous(pads, plan, layout):
    if plan == "one_pass":
        kv_len = 64
    else:
        kv_len = next(
            (
                n
                for n in (2048, 8192)
                if lang._qwen3_5_sdpa_vector_plan(n - max(pads), Q_HEADS, KV_HEADS)[0]
                == "two_pass"
            ),
            None,
        )
        if kv_len is None:
            pytest.skip("no small KV length on this GPU selects the two-pass plan")
    assert {
        lang._qwen3_5_sdpa_vector_plan(kv_len - pad, Q_HEADS, KV_HEADS)[0]
        for pad in pads
    } == {plan}
    mx.random.seed(0)
    queries = mx.random.normal((len(pads), Q_HEADS, 1, HEAD_DIM)).astype(mx.bfloat16)
    keys, values = strided_kv_views(len(pads), kv_len, layout)

    out = lang._qwen3_5_ragged_decode_attention(queries, keys, values, pads, SCALE)
    expected = lang._qwen3_5_ragged_decode_attention(
        queries, mx.contiguous(keys), mx.contiguous(values), pads, SCALE
    )

    if out is None or expected is None:
        pytest.skip("this GPU declines the fast path for this shape")
    # Strided K/V are read in place instead of copied; the kernel must produce
    # exactly what it produces for a row-contiguous copy of the same values.
    assert mx.array_equal(out, expected).item()


def _assert_allclose(actual, expected, atol=1e-5, rtol=1e-5):
    mx.eval(actual, expected)
    np.testing.assert_allclose(
        np.array(actual), np.array(expected), atol=atol, rtol=rtol
    )


@pytest.mark.parametrize("num_features", [2, 4])
def test_paddleocr_vl_rejects_feature_count_mismatch(num_features):
    from mlx_vlm.models.paddleocr_vl import Model

    ids = mx.array([[1, 9, 9], [9, 1, 1]])
    features = mx.zeros((num_features, 2))
    embeds = mx.zeros((*ids.shape, 2))
    with pytest.raises(
        ValueError, match=f"3 image tokens for {num_features} image features"
    ):
        Model.merge_input_ids_with_image_features(9, features, embeds, ids)


def test_paddleocr_vl_merges_image_features_in_batch_order():
    from mlx_vlm.models.paddleocr_vl import Model

    ids = mx.array([[1, 9, 9], [1, 1, 1], [9, 1, 1]])
    features = mx.array([[10, 11], [20, 21], [30, 31]])
    embeds = mx.zeros((*ids.shape, 2))
    merged = Model.merge_input_ids_with_image_features(9, features, embeds, ids)
    assert merged.tolist() == [
        [[0, 0], [10, 11], [20, 21]],
        [[0, 0], [0, 0], [0, 0]],
        [[30, 31], [0, 0], [0, 0]],
    ]


def _tiny_vision_model():
    return VisionModel(
        VisionConfig(
            model_type="paddleocr_vl",
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_channels=3,
            image_size=4,
            patch_size=2,
            spatial_merge_size=1,
        )
    )


def test_rfdetr_small_variant_matches_checkpoint_layout():
    from mlx_vlm.models.rfdetr import Model, ModelConfig
    from mlx_vlm.models.rfdetr.convert import MODEL_VARIANTS

    # Roboflow RFDETRSmallConfig: 512px, patch 16, 32x32 position grid, 2 windows
    config = ModelConfig.from_dict(copy.deepcopy(MODEL_VARIANTS["small"]["config"]))
    model = Model(config)
    backbone = model.backbone

    # Shapes of the rf-detr-small.pth backbone tensors
    assert backbone.embeddings.position_embeddings.shape == (1, 1 + 32 * 32, 384)
    assert backbone.embeddings.patch_embeddings.projection.weight.shape == (
        384,
        16,
        16,
        3,
    )
    assert backbone.num_windows == backbone.embeddings.num_windows == 2
    # Stages 3, 6, 9, 12 are the outputs of blocks 2, 5, 8, 11; blocks 3, 6, 9
    # use global attention and the rest are windowed.
    assert backbone.config.out_feature_indexes == [2, 5, 8, 11]
    assert sorted(backbone.window_block_indexes) == [0, 1, 2, 4, 5, 7, 8, 10, 11]

    res = config.resolution
    features = backbone(mx.zeros((1, res, res, 3)))
    assert [f.shape for f in features] == [(1, 32, 32, 384)] * 4


def test_paddle_attention_uses_no_mask_for_single_segment():
    attention = Attention(dim=8, num_heads=2)
    hidden_states = mx.random.uniform(shape=(4, 8))
    seen = {}

    def sdpa(q, k, v, scale=None, mask=None):
        seen["mask"] = mask
        return mx.zeros_like(q)

    with patch.object(mx.fast, "scaled_dot_product_attention", side_effect=sdpa):
        output = attention(
            hidden_states, mx.array([0, 4], dtype=mx.int32), mx.zeros((4, 2))
        )
        mx.eval(output)
    assert seen["mask"] is None


@pytest.mark.parametrize(
    "second_grid,fast_path",
    [([1, 2, 2], True), ([1, 1, 4], False)],
    ids=["same-grid", "mixed-grid"],
)
@pytest.mark.parametrize("packed", [False, True])
def test_paddle_batch_matches_packed_fallback(second_grid, fast_path, packed):
    model = _tiny_vision_model()
    pixels = mx.random.uniform(shape=(2, 4, 3, 2, 2))
    grid = mx.array([[1, 2, 2], second_grid], dtype=mx.int32)
    if packed:
        pixels = pixels.reshape(1, 8, 3, 2, 2)
    with patch.object(
        mx.fast,
        "scaled_dot_product_attention",
        wraps=mx.fast.scaled_dot_product_attention,
    ) as sdpa:
        output = model(pixels, grid, output_hidden_states=False)
    assert sdpa.call_args.args[0].shape[0] == (2 if fast_path else 1)
    assert (sdpa.call_args.kwargs["mask"] is None) == fast_path
    # Requesting hidden states forces the masked reference path for both layouts.
    expected = model(pixels.reshape(1, 8, 3, 2, 2), grid, output_hidden_states=True)
    assert output.shape == (8, 1024)
    _assert_allclose(output, expected)


def test_paddle_accepts_packed_patches_of_mixed_sizes():
    # The trainer concatenates differently sized images to (total, C, H, W).
    model = _tiny_vision_model()
    first = mx.random.uniform(shape=(4, 3, 2, 2))
    second = mx.random.uniform(shape=(6, 3, 2, 2))
    grid = mx.array([[1, 2, 2], [1, 2, 3]], dtype=mx.int32)
    output = model(mx.concatenate([first, second]), grid)
    expected = mx.concatenate(
        [model(first[None], grid[:1]), model(second[None], grid[1:])]
    )
    assert output.shape == (10, 1024)
    _assert_allclose(output, expected)


@pytest.mark.parametrize(
    "batch,size,image_size",
    [
        (1, (32, 32), (384, 384)),
        (2, (5, 7), (47, 50)),
        (1, (9, 6), (17, 22)),
        (2, (3, 4), (7, 30)),
    ],
)
def test_rfdetr_segmentation_upsample_matches_gather_reference(batch, size, image_size):
    from mlx_vlm.models.rfdetr.segmentation import SegmentationHead

    head = SegmentationHead(in_dim=16, num_blocks=1)
    features = mx.random.normal((batch, *size, 16), key=mx.random.key(0))
    queries = mx.random.normal((batch, 3, 16), key=mx.random.key(1))
    out_h, out_w = image_size[0] // 4, image_size[1] // 4

    # align_corners=True bilinear from four corner gathers
    def taps(n_in, n_out):
        pos = mx.linspace(0, n_in - 1, n_out)
        lo = mx.minimum(mx.floor(pos).astype(mx.int32), n_in - 1)
        return lo, mx.minimum(lo + 1, n_in - 1), pos - lo

    y0, y1, fy = taps(size[0], out_h)
    x0, x1, fx = taps(size[1], out_w)
    fy, fx = fy[:, None, None], fx[None, :, None]
    top, bottom = (
        r[:, :, x0] * (1 - fx) + r[:, :, x1] * fx
        for r in (features[:, y0], features[:, y1])
    )
    upsampled = top * (1 - fy) + bottom * fy

    # Already at the target size, so the head skips its own resize
    expected = head(upsampled, queries, (out_h * 4, out_w * 4))
    # Sample positions can differ by one float32 ulp from the reference's
    _assert_allclose(head(features, queries, image_size), expected, atol=1e-4)


@pytest.fixture
def two_pass_inputs():
    kv_len = two_pass_kv_len()
    if kv_len is None:
        pytest.skip("no KV length on this GPU selects the two-pass plan")
    return inputs(kv_len)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("grid_dtype", [None, mx.float32])
def test_grid_sample_half_precision_matches_float32(dtype, grid_dtype):
    if not mx.metal.is_available():
        pytest.skip("Metal kernels are unavailable on this host")

    mx.random.seed(0)
    x = mx.random.normal((2, 12, 10, 8)).astype(dtype)
    grid = mx.random.uniform(-1.1, 1.1, (2, 7, 5, 2)).astype(grid_dtype or dtype)
    expected = grid_sample(x.astype(mx.float32), grid.astype(mx.float32))
    actual = grid_sample(x, grid)
    mx.eval(actual)  # surface kernel build errors here rather than in np.array
    assert actual.dtype == dtype
    # Only the final rounding to `dtype` should separate the two.
    rtol = 2**-8 if dtype == mx.bfloat16 else 2**-10
    np.testing.assert_allclose(
        np.array(actual.astype(mx.float32)), np.array(expected), rtol=rtol, atol=1e-6
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("latent,rope", [(16, 0), (16, 4), (512, 0), (512, 64)])
@pytest.mark.parametrize("batch", [1, 3])
def test_mistral_large4_sparse_mla_strided_cache_and_mask(dtype, latent, rope, batch):
    from mlx_vlm.models.mistral_large4.mla_kernel import sparse_mla

    mx.random.seed(17)
    heads, length = 4, 257
    q = mx.random.normal((batch, heads, 1, latent)).astype(dtype)
    qr = mx.random.normal((batch, heads, 1, rope)).astype(dtype)
    kv = mx.random.normal((batch, 1, length + 13, latent)).astype(dtype)[:, :, :length]
    kr = mx.random.normal((batch, 1, length + 13, rope)).astype(dtype)[:, :, :length]
    indices = mx.broadcast_to(mx.arange(0, length, 2)[None], (batch, 129))
    limits = mx.array([length - 9] if batch == 1 else [length - 9, 97, 0])
    mask = mx.arange(length)[None, None, None, :] < limits[:, None, None, None]
    actual = sparse_mla(
        q, qr, kv, kr, indices, mask, 128**-0.5, chunk=64 if batch == 1 else 128
    )

    def numpy(x):
        return np.array(x.astype(mx.float32)).astype(np.float64)

    selected = np.array(indices)[:, None, :, None]
    values = np.take_along_axis(numpy(kv), selected, axis=2)
    keys = np.take_along_axis(numpy(kr), selected, axis=2)
    scores = (
        numpy(q) @ values.swapaxes(-1, -2) + numpy(qr) @ keys.swapaxes(-1, -2)
    ) * 128**-0.5
    valid = np.take_along_axis(np.array(mask), np.array(indices)[:, None, None], -1)
    scores = np.where(valid, scores, -np.inf)
    maximum = np.max(scores, axis=-1, keepdims=True)
    probabilities = np.exp(scores - np.where(np.isfinite(maximum), maximum, 0))
    denominator = probabilities.sum(axis=-1, keepdims=True)
    probabilities /= np.where(denominator > 0, denominator, 1)
    expected = mx.array((probabilities @ values).astype(np.float32)).astype(dtype)
    actual, expected = numpy(actual), numpy(expected)
    assert np.isfinite(actual).all()
    relative_l2 = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert relative_l2 < (1e-3 if dtype == mx.bfloat16 else 1e-5)
    if batch == 3:
        np.testing.assert_array_equal(actual[-1], 0)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("context", [127, 129, 257, 2051])
@pytest.mark.parametrize("rope", [0, 64])
def test_mistral_large4_sparse_block_queries_match_decode(dtype, context, rope):
    from mlx_vlm.models.mistral_large4.block_mla_kernel import block_sparse_mla
    from mlx_vlm.models.mistral_large4.mla_kernel import sparse_mla

    mx.random.seed(71)
    b, h, length, d = 3, 4, 4, 512
    q = mx.random.normal((b, h, length, d)).astype(dtype)
    qr = mx.random.normal((b, h, length, rope)).astype(dtype)
    kv = mx.random.normal((b, 1, context, d)).astype(dtype)
    kr = mx.random.normal((b, 1, context, rope)).astype(dtype)
    counts = []
    selected = []
    masks = []
    expected = []
    for t in range(length):
        end = context - length + t + 1
        k = min(end, 2048)
        indices = mx.sort(
            mx.argsort(mx.random.uniform(shape=(b, end)), axis=-1)[:, :k], axis=-1
        )
        # Unequal row lengths plus one fully masked row.
        lower = mx.array([0, 5, context])[:, None, None, None]
        upper = mx.array([end, end - 2, end])[:, None, None, None]
        mask = (mx.arange(context)[None, None, None, :] >= lower) & (
            mx.arange(context)[None, None, None, :] < upper
        )
        expected.append(
            sparse_mla(
                q[:, :, t : t + 1],
                qr[:, :, t : t + 1],
                kv[:, :, :end],
                kr[:, :, :end],
                indices,
                mask[..., :end],
                0.125,
                chunk=128,
            )
        )
        masks.append(mask)
        selected.append(indices)
        counts.append(k)
    width = max(counts)
    indices = mx.stack(
        [mx.pad(i, [(0, 0), (0, width - i.shape[-1])]) for i in selected], axis=1
    )
    actual = block_sparse_mla(
        q, qr, kv, kr, indices, mx.concatenate(masks, axis=2), 0.125, counts, chunk=128
    )
    np.testing.assert_array_equal(
        np.array(actual.astype(mx.float32)),
        np.array(mx.concatenate(expected, axis=2).astype(mx.float32)),
    )


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("scale_name", [None, "weight_scale_2", "weight_global_scale"])
@pytest.mark.parametrize("down", [False, True])
def test_mistral_large4_masked_nvfp4_route_ownership_and_rounding(
    dtype, scale_name, down
):
    from mlx_vlm.models.mistral_large4.moe_kernel import masked_qmv

    mx.random.seed(93)
    k, n = 512, 24
    linear = QuantizedSwitchLinear(
        k, n, 4, bias=False, group_size=16, bits=4, mode="nvfp4"
    )
    if scale_name is not None:
        linear = ScaledQuantizedSwitchLinear(
            linear, mx.array([0.125, 0.77, 1.23, 2.5]), scale_name
        )
    # One batch has no local experts, one has all, one has mixed ownership.
    ids = mx.array([[-1, -1, -1, -1], [0, 1, 2, 3], [-1, 2, 3, -1]], mx.int32)
    x = mx.random.normal((3, 4 if down else 1, 1, k)).astype(dtype)
    x[0] = float("nan")  # Unowned routes must not read inputs or weights.
    actual = masked_qmv(x, linear, ids)
    expected = linear(x, mx.maximum(ids, 0)).squeeze(-2)
    expected = mx.where(ids[..., None] >= 0, expected, 0)
    np.testing.assert_array_equal(
        np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32))
    )


@pytest.mark.parametrize("scale_name", ["weight_scale_2", "weight_global_scale"])
def test_mistral_large4_masked_nvfp4_tensor_scale_and_noncontiguous_input(scale_name):
    from mlx_vlm.models.mistral_large4.moe_kernel import masked_qmv

    mx.random.seed(19)
    linear = QuantizedSwitchLinear(
        512, 16, 3, bias=False, group_size=16, bits=4, mode="nvfp4"
    )
    linear = ScaledQuantizedSwitchLinear(linear, mx.array(0.73), scale_name)
    x = mx.random.normal((2, 1, 1, 1024)).astype(mx.bfloat16)[..., ::2]
    ids = mx.array([[0, -1, 2], [-1, 1, -1]], mx.int32)
    actual = masked_qmv(x, linear, ids)
    expected = mx.where(
        ids[..., None] >= 0, linear(x, mx.maximum(ids, 0)).squeeze(-2), 0
    )
    np.testing.assert_array_equal(
        np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32))
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize(
    "batch,length,routes",
    [
        (1, 2, 3),
        (2, 3, 3),
        (4, 8, 3),
        (2, 2, 8),
        (2, 3, 8),
        (2, 4, 8),
        (2, 8, 8),
        (4, 2, 8),
        (4, 8, 8),
    ],
)
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_masked_switch_glu_matches_independent_decode(batch, length, routes, dtype):
    from mlx_vlm.models.linear import tokenwise
    from mlx_vlm.models.switch_layers import SwitchGLU

    mx.random.seed(94)
    experts = SwitchGLU(512, 256, 4)
    for name, inputs, outputs in (
        ("up_proj", 512, 256),
        ("gate_proj", 512, 256),
        ("down_proj", 256, 512),
    ):
        projection = QuantizedSwitchLinear(
            inputs, outputs, 4, bias=False, group_size=16, bits=4, mode="nvfp4"
        )
        experts[name] = ScaledQuantizedSwitchLinear(
            projection, mx.array([0.125, 0.77, 1.23, 2.5]), "weight_scale_2"
        )
    experts.eval()
    x = mx.random.normal((batch, length, 512)).astype(dtype)
    ids = mx.random.randint(-1, 4, (batch, length, routes))
    actual = experts.masked(x, ids)
    expected = mx.where(
        ids[..., None] >= 0,
        tokenwise(experts, x, mx.maximum(ids, 0)),
        0,
    )
    np.testing.assert_array_equal(
        np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32))
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("scale_name", [None, "weight_scale_2", "weight_global_scale"])
def test_paired_masked_nvfp4_boundaries_and_rounding(dtype, scale_name):
    from mlx_vlm.models.masked_quantized import paired_masked_qmv

    mx.random.seed(95)
    projection = QuantizedSwitchLinear(
        512, 24, 4, bias=False, group_size=16, bits=4, mode="nvfp4"
    )
    if scale_name is not None:
        projection = ScaledQuantizedSwitchLinear(
            projection, mx.array([0.125, 0.77, 1.23, 2.5]), scale_name
        )
    ids = mx.array([-1, -1, -1, 2, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, -1, 3])
    x = mx.random.normal((16, 1024)).astype(dtype)
    x[:2] = float("nan")
    x = x[:, ::2]
    actual = paired_masked_qmv(x, projection, ids)
    expected = projection(x[:, None, None], mx.maximum(ids, 0)[:, None]).reshape(16, 24)
    expected = mx.where(ids[:, None] >= 0, expected, 0)
    np.testing.assert_array_equal(
        np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32))
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("width", [256, 512, 768])
@pytest.mark.parametrize("mode", ["nvfp4", "mxfp8"])
def test_grouped_masked_float_quantized_boundaries(dtype, width, mode):
    from mlx_vlm.models.masked_quantized import (
        grouped_masked_qmv,
        paired_masked_mxfp8_qmv,
    )

    mx.random.seed(96)
    projection = QuantizedSwitchLinear(
        width,
        24,
        4,
        bias=False,
        group_size=16 if mode == "nvfp4" else 32,
        bits=4 if mode == "nvfp4" else 8,
        mode=mode,
    )
    if mode == "nvfp4":
        projection = ScaledQuantizedSwitchLinear(
            projection, mx.array([0.125, 0.77, 1.23, 2.5]), "weight_scale_2"
        )
    ids = mx.array([-1, -1, -1, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])
    x = mx.random.normal((16, width * 2)).astype(dtype)[:, ::2]
    x[:3] = float("nan")
    kernel = grouped_masked_qmv if mode == "nvfp4" else paired_masked_mxfp8_qmv
    actual = kernel(x, projection, ids)
    expected = projection(x[:, None, None], mx.maximum(ids, 0)[:, None]).reshape(16, 24)
    expected = mx.where(ids[:, None] >= 0, expected, 0)
    np.testing.assert_array_equal(
        np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32))
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "batch,length,routes", [(1, 1, 8), (2, 3, 8), (4, 8, 8), (3, 3, 3), (8, 3, 8)]
)
def test_masked_mxfp8_switch_glu_matches_independent_decode(
    batch, length, routes, dtype
):
    from mlx_vlm.models.linear import tokenwise
    from mlx_vlm.models.switch_layers import SwitchGLU

    mx.random.seed(97)
    experts = SwitchGLU(512, 256, 4)
    for name, inputs, outputs in (
        ("up_proj", 512, 256),
        ("gate_proj", 512, 256),
        ("down_proj", 256, 512),
    ):
        experts[name] = QuantizedSwitchLinear(
            inputs, outputs, 4, bias=False, group_size=32, bits=8, mode="mxfp8"
        )
    experts.eval()
    x = mx.random.normal((batch, length, 512)).astype(dtype)
    ids = mx.random.randint(-1, 4, (batch, length, routes))
    actual = experts.masked(x, ids)
    expected = mx.where(
        ids[..., None] >= 0, tokenwise(experts, x, mx.maximum(ids, 0)), 0
    )
    np.testing.assert_array_equal(
        np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32))
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize(
    "inputs,outputs", [(4608, 6144), (4608, 1024), (4608, 768), (6144, 4608)]
)
def test_inkling2_partitioned_projection_preserves_native_matrix_reduction(
    rank, inputs, outputs
):
    from types import SimpleNamespace

    from mlx_vlm.models.inkling2.language import Attention

    mx.random.seed(98)
    full = nn.Linear(inputs, outputs, bias=False)
    full.weight = full.weight.astype(mx.bfloat16)
    local = nn.Linear(inputs, outputs // 2, bias=False)
    start = rank * (outputs // 2)
    local.weight = mx.contiguous(full.weight[start : start + outputs // 2])
    attention = SimpleNamespace(sharding_group=SimpleNamespace(rank=lambda: rank))
    for length in (1, 3, 4, 8, 32, 128):
        x = mx.random.normal((4, length, inputs)).astype(mx.bfloat16)
        actual = Attention._project(attention, local, x)
        expected = full(x)[..., start : start + outputs // 2]
        np.testing.assert_array_equal(
            np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32))
        )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("batch,length", [(1, 1), (2, 1), (2, 4), (8, 4)])
@pytest.mark.parametrize("start", [0, 4])
def test_mistral_large4_compiled_local_experts_match_decode(
    dtype, batch, length, start
):
    from mlx_vlm.models.linear import tokenwise
    from mlx_vlm.models.mistral_large4 import speculative_verifier as verifier
    from mlx_vlm.models.mistral_large4.config import TextConfig
    from mlx_vlm.models.mistral_large4.language import MoE
    from mlx_vlm.models.mistral_large4.moe_kernel import masked_qmv

    mx.random.seed(79)
    ffn = MoE(
        TextConfig(
            hidden_size=512,
            moe_intermediate_size=512,
            n_routed_experts=8,
            expert_start=start,
            expert_end=start + 4,
            n_shared_experts=0,
            nvfp4=True,
        )
    )
    for name in ("w1", "w3", "w2"):
        setattr(
            ffn.experts,
            name,
            ScaledQuantizedSwitchLinear(
                getattr(ffn.experts, name),
                mx.array([0.25, 0.5, 1.0, 0.75]),
                "weight_scale_2",
            ),
        )
    ffn.eval()
    ffn.gate.weight = ffn.gate.weight.astype(dtype)
    x = mx.random.normal((batch, length, 512)).astype(dtype)
    indices, weights = tokenwise(ffn.route, x)
    local = mx.where(
        (indices >= start) & (indices < start + 4), indices.astype(mx.int32) - start, -1
    )
    order = mx.argsort(local.reshape(-1))
    inverse = mx.argsort(order)
    rx = x.reshape(-1, 512)[order // 4, None]
    ri = local.reshape(-1)[order, None]
    gate = masked_qmv(rx, ffn.experts.w1, ri)
    up = masked_qmv(rx, ffn.experts.w3, ri)
    reference = masked_qmv(nn.silu(gate) * up, ffn.experts.w2, ri)[inverse].reshape(
        batch, length, 4, 512
    )
    modules = [ffn.experts.w1, ffn.experts.w3, ffn.experts.w2]
    output, actual_weights = verifier.local_experts(
        x,
        ffn.gate.weight,
        [m.weight for m in modules],
        [m.scales for m in modules],
        [verifier.expert_factor(m) for m in modules],
        start,
        1.0,
    )
    np.testing.assert_array_equal(
        np.array(actual_weights.astype(mx.float32)),
        np.array(weights.astype(mx.float32)),
    )
    np.testing.assert_array_equal(
        np.array(output.astype(mx.float32)),
        np.array(reference.astype(mx.float32)),
    )


def test_mistral_large4_compiled_indexer_growing_cache_and_head_dimensions():
    from mlx_vlm.models.mistral_large4.language import _compiled_indexer_scores

    mx.random.seed(23)
    for batch, length, dim in ((1, 65, 16), (3, 79, 16), (1, 65, 32), (1, 97, 16)):
        q = mx.random.normal((batch, 4, 1, dim)).astype(mx.bfloat16)
        k = mx.random.normal((batch, length + 13, dim)).astype(mx.bfloat16)[:, :length]
        weights = mx.random.normal((batch, 4, 1)) * 0.5
        mask = mx.broadcast_to(
            mx.arange(length)[None, None, None, :] < length - 7,
            (batch, 1, 1, length),
        )
        actual = _compiled_indexer_scores(q, k, weights, mask, dim**-0.5)
        scores = np.maximum(
            np.array(q.astype(mx.float32))
            @ np.array(k.astype(mx.float32))[:, None].swapaxes(-1, -2)
            * dim**-0.5,
            0,
        )
        expected = np.where(
            np.array(mask)[:, 0],
            (scores * np.array(weights)[..., None]).sum(axis=1),
            -np.inf,
        )
        np.testing.assert_allclose(np.array(actual), expected, atol=1e-5, rtol=1e-5)
        selected = mx.sort(mx.argpartition(-actual, kth=7, axis=-1)[..., :8])
        expected_topk = np.sort(np.argpartition(-expected, kth=7, axis=-1)[..., :8])
        np.testing.assert_array_equal(np.array(selected), expected_topk)


# Rotary embeddings


def test_mistral_large4_rotary_pair_layout_and_position_scaling():
    from mlx_vlm.models.mistral_large4.language import SoftmaxScaling, rotate

    x = mx.array([[[[1.0, 2.0, 3.0, 4.0]]]])
    cos, sin = mx.array([[[[0.0, 1.0]]]]), mx.array([[[[1.0, 0.0]]]])
    np.testing.assert_array_equal(
        np.array(rotate(x, cos, sin)), [[[[-2.0, 3.0, 1.0, 4.0]]]]
    )
    scaling = SoftmaxScaling(2)
    scaling.s = mx.array([0.25, -0.5])
    scaling.b = mx.array([1.0, 2.0])
    positions = mx.array([[0, 3]])
    actual = scaling(mx.ones((1, 2, 2, 3)), positions)
    expected = np.array(
        [[[1.0, 1.0 + 0.25 * np.log(4)], [2.0, 2.0 - 0.5 * np.log(4)]]]
    )[..., None]
    np.testing.assert_allclose(
        np.array(actual), np.broadcast_to(expected, (1, 2, 2, 3)), atol=1e-6
    )


# Multimodal position IDs

QWEN_STYLE_MODULES = [
    "mlx_vlm.models.glm4v.language",
    "mlx_vlm.models.glm4v_moe.language",
    "mlx_vlm.models.paddleocr_vl.language",
    "mlx_vlm.models.qwen2_vl.language",
    "mlx_vlm.models.qwen2_5_vl.language",
    "mlx_vlm.models.qwen3_5.language",
    "mlx_vlm.models.qwen3_omni_moe.language",
    "mlx_vlm.models.qwen3_vl.language",
    "mlx_vlm.models.qwen3_vl_moe.language",
]


def _mrope_config():
    return SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=101,
        video_token_id=102,
        vision_start_token_id=100,
    )


@pytest.mark.parametrize("module_name", QWEN_STYLE_MODULES)
def test_mrope_rope_index_handles_fully_masked_rows(module_name):
    module = importlib.import_module(module_name)
    lm = module.LanguageModel.__new__(module.LanguageModel)
    lm.config = _mrope_config()

    input_ids = mx.array([[0, 0, 0, 0], [10, 100, 101, 11]], dtype=mx.int32)
    attention_mask = mx.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=mx.int32)
    image_grid_thw = mx.array([[1, 2, 2]], dtype=mx.int32)

    position_ids, rope_deltas = lm.get_rope_index(
        input_ids, image_grid_thw=image_grid_thw, attention_mask=attention_mask
    )
    mx.eval(position_ids, rope_deltas)

    assert position_ids.shape == (3, 2, 4)
    assert rope_deltas.shape == (2, 1)
    assert rope_deltas.tolist()[0] == [0]


def _qwen2_5_vl_rope_model(tokens_per_second=2):
    module = importlib.import_module("mlx_vlm.models.qwen2_5_vl.language")
    lm = module.LanguageModel.__new__(module.LanguageModel)
    config = _mrope_config()
    config.vision_config.tokens_per_second = tokens_per_second
    lm.config = config
    return lm


def test_qwen2_5_vl_video_rope_index_scales_temporal_positions():
    lm = _qwen2_5_vl_rope_model()
    # vision_start + two video tokens (grid 2x2x2, merge 2) + two text tokens.
    input_ids = mx.array([[100, 102, 102, 5, 6]], dtype=mx.int32)
    video_grid_thw = mx.array([[2, 2, 2]], dtype=mx.int32)

    # Without second_per_grid_ts each temporal grid defaults to one second,
    # so temporal positions step by tokens_per_second (2), not by 1.
    position_ids, deltas = lm.get_rope_index(input_ids, video_grid_thw=video_grid_thw)
    mx.eval(position_ids, deltas)
    # get_rope_index returns integer positions (HF LongTensor parity), even
    # though the temporal axis is scaled through a float intermediate.
    assert position_ids.dtype == mx.int32
    assert position_ids[0, 0].tolist() == [0, 1, 3, 4, 5]
    assert position_ids[1, 0].tolist() == [0, 1, 1, 4, 5]
    assert position_ids[2, 0].tolist() == [0, 1, 1, 4, 5]
    assert deltas.tolist() == [[1]]

    # Explicit seconds-per-grid rescales the temporal axis only.
    for seconds in ([0.5], mx.array([0.5])):
        position_ids, deltas = lm.get_rope_index(
            input_ids, video_grid_thw=video_grid_thw, second_per_grid_ts=seconds
        )
        mx.eval(position_ids, deltas)
        assert position_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
        assert position_ids[1, 0].tolist() == [0, 1, 1, 3, 4]
        assert deltas.tolist() == [[0]]


def test_qwen2_5_vl_video_rope_index_uses_per_video_seconds():
    lm = _qwen2_5_vl_rope_model()
    input_ids = mx.array([[100, 102, 102, 100, 102, 102, 5]], dtype=mx.int32)
    video_grid_thw = mx.array([[2, 2, 2], [2, 2, 2]], dtype=mx.int32)

    position_ids, deltas = lm.get_rope_index(
        input_ids,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=[0.5, 1.0],
    )
    mx.eval(position_ids, deltas)
    assert position_ids[0, 0].tolist() == [0, 1, 2, 3, 4, 6, 7]
    assert deltas.tolist() == [[1]]


def test_qwen2_5_vl_fractional_video_positions_do_not_accumulate_across_clips():
    lm = _qwen2_5_vl_rope_model()
    tokens = mx.array([[100, 102, 102, 100, 102, 102, 5]])
    positions, deltas = lm.get_rope_index(
        tokens,
        video_grid_thw=mx.array([[2, 2, 2], [2, 2, 2]]),
        second_per_grid_ts=mx.array([0.75, 0.75]),
    )
    # Transformers 4.49 quantizes each temporal index before advancing the
    # next span from the maximum position of the previous span.
    assert positions[0, 0].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert deltas.dtype == tokens.dtype
    assert deltas.item() == 0


def test_qwen2_5_vl_image_rope_index_keeps_unit_temporal_spacing():
    lm = _qwen2_5_vl_rope_model()
    input_ids = mx.array([[100, 101, 5, 6]], dtype=mx.int32)
    image_grid_thw = mx.array([[1, 2, 2]], dtype=mx.int32)

    baseline, _ = lm.get_rope_index(input_ids, image_grid_thw=image_grid_thw)
    scaled, _ = lm.get_rope_index(
        input_ids, image_grid_thw=image_grid_thw, second_per_grid_ts=[0.5]
    )
    mx.eval(baseline, scaled)
    assert mx.array_equal(baseline, scaled)
    assert baseline[0, 0].tolist() == [0, 1, 2, 3]


def test_glm_ocr_rope_index_handles_fully_masked_rows():
    module = importlib.import_module("mlx_vlm.models.glm_ocr.language")
    lm = module.LanguageModel.__new__(module.LanguageModel)
    lm.config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=101,
        video_token_id=102,
    )

    input_ids = mx.array([[0, 0, 0, 0], [10, 101, 11, 12]], dtype=mx.int32)
    attention_mask = mx.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=mx.int32)
    image_grid_thw = mx.array([[1, 2, 2]], dtype=mx.int32)

    position_ids, rope_deltas = lm.get_rope_index(
        input_ids, image_grid_thw=image_grid_thw, attention_mask=attention_mask
    )
    mx.eval(position_ids, rope_deltas)

    assert position_ids.shape == (3, 2, 4)
    assert rope_deltas.shape == (2, 1)
    assert rope_deltas.tolist()[0] == [0]


def test_glm_ocr_trainer_forward_keeps_attention_causal():
    module = importlib.import_module("mlx_vlm.models.glm_ocr.language")
    config_module = importlib.import_module("mlx_vlm.models.glm_ocr.config")
    text_config = config_module.TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=2,
    )
    config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=62,
        video_token_id=63,
    )
    mx.random.seed(0)
    lm = module.LanguageModel(text_config, config)

    lm.model_type = "glm_ocr"
    runtime = importlib.import_module("mlx_vlm.trainer.vlm.cross_entropy.runtime")

    def forward(input_ids, pixel_values, mask, **kwargs):
        lm._position_ids = None
        lm._rope_deltas = None
        return lm(input_ids, mask=mask)

    forward.model_type = "glm_ocr"

    def prefix_logits(last_token):
        input_ids = mx.array([[1, 2, 3, 4, last_token]], dtype=mx.int32)
        batch = {"input_ids": input_ids, "attention_mask": mx.ones_like(input_ids)}
        logits = runtime.forward_vlm_logits(
            forward, input_ids, batch["attention_mask"], batch
        )
        return logits[:, :-1]

    assert mx.allclose(prefix_logits(5), prefix_logits(40), atol=1e-5)


def test_ernie_mrope_rope_index_handles_empty_rows():
    module = importlib.import_module("mlx_vlm.models.ernie4_5_moe_vl.language")
    lm = module.LanguageModel.__new__(module.LanguageModel)
    lm.config = _mrope_config()

    input_ids = mx.zeros((2, 0), dtype=mx.int32)
    image_grid_thw = mx.zeros((0, 3), dtype=mx.int32)

    position_ids, rope_deltas = lm.get_rope_index(
        input_ids, image_grid_thw=image_grid_thw
    )
    mx.eval(position_ids, rope_deltas)

    assert position_ids.shape == (2, 0, 3)
    assert rope_deltas.shape == (2,)
    assert rope_deltas.tolist() == [0, 0]


# Rotary implementations and batched offsets


def _max_diff(a, b):
    return mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()


def _assert_pair_close(actual, expected, *, atol=1e-4):
    mx.eval(*actual, *expected)
    assert _max_diff(actual[0], expected[0]) < atol
    assert _max_diff(actual[1], expected[1]) < atol


def _disable_metal_fast_path(fn):
    has_metal = rope_utils._HAS_METAL
    rope_utils._HAS_METAL = False
    try:
        return fn()
    finally:
        rope_utils._HAS_METAL = has_metal


def _position_ids(batch=2, seq_len=4):
    base = mx.arange(batch * seq_len, dtype=mx.int32).reshape(batch, seq_len)
    return mx.stack([base, base + 3, base + 7])


def test_eager_rope_per_batch_offset_does_not_expand_seq():
    """Per-batch (array) offsets from batch caches must keep S, not grow it.

    Regression for the batched-path crash on multi-request streaming:
    ``_eager_rope_angles`` used ``arange(S) + offset`` which broadcast the
    batch-sized offset along the seq dim (S=1 -> S=B), so the attention mask
    (N=1) no longer matched the keys (S=B) and
    ``mx.fast.scaled_dot_product_attention`` raised
    ``Shapes (B,1,1,window) and (B,H,B,window+1) cannot be broadcast``.
    """
    rope = initialize_rope(
        dims=128,
        base=500000.0,
        traditional=False,
        scaling_config={"rope_type": "default"},
        implementation="eager",
    )
    assert isinstance(rope, EagerRoPE)

    rng = mx.random.key(0)
    x = mx.random.normal(key=rng, shape=(2, 32, 1, 128)).astype(mx.float32)
    offsets = mx.array([86, 34258], dtype=mx.int32)

    out = rope(x, offset=offsets)
    assert out.shape == x.shape, f"seq dim expanded: {out.shape} != {x.shape}"

    # Per-batch array offset must equal per-row scalar application.
    ref = mx.concatenate([rope(x[0:1], offset=86), rope(x[1:2], offset=34258)], axis=0)
    assert bool(mx.array_equal(out, ref).item())

    # Multi-token batch: (B, S) positions, still per-row equal to scalars.
    x2 = mx.random.normal(key=mx.random.key(1), shape=(2, 32, 3, 128)).astype(
        mx.float32
    )
    out2 = rope(x2, offset=offsets)
    ref2 = mx.concatenate(
        [rope(x2[0:1], offset=86), rope(x2[1:2], offset=34258)], axis=0
    )
    assert bool(mx.array_equal(out2, ref2).item())

    # Traditional layout follows the same rule.
    rope_t = initialize_rope(
        dims=128,
        base=500000.0,
        traditional=True,
        scaling_config={"rope_type": "default"},
        implementation="eager",
    )
    out3 = rope_t(x, offset=offsets)
    assert out3.shape == x.shape
    ref3 = mx.concatenate(
        [rope_t(x[0:1], offset=86), rope_t(x[1:2], offset=34258)], axis=0
    )
    assert bool(mx.array_equal(out3, ref3).item())

    # 0-d array offset (mx.array(86)) takes the same single code path as a
    # scalar int and must stay bit-identical to it.
    out4 = rope(x, offset=mx.array(86, dtype=mx.float32))
    ref4 = rope(x, offset=86)
    assert bool(mx.array_equal(out4, ref4).item())


def test_proportional_rope_evals_private_helper_arrays_on_init(monkeypatch):
    eval_args = []
    monkeypatch.setattr(mx, "eval", lambda *args: eval_args.append(args))

    class Host(nn.Module):
        def __init__(self):
            super().__init__()
            self.rope = ProportionalRoPE(
                dims=8, scaling_config={"partial_rotary_factor": 0.25}
            )

    host = Host()

    assert isinstance(host.rope, nn.Module)
    assert tree_flatten(host.parameters()) == []
    assert tree_flatten(host.trainable_parameters()) == []
    eager_arrays = host.rope.eager_eval_arrays()
    assert eager_arrays[0] is host.rope.freqs
    assert len(eval_args) == 1
    assert eval_args[0][0] is eager_arrays[0]


# TODO: Refactor this file into separate test classes for each RoPE variant.
@pytest.mark.parametrize(
    "style",
    [
        "chunked",
        "interleaved",
        "sectioned_half_split",
        "sectioned_even_odd",
        "split_select",
    ],
)
def test_mrope_apply_rotary_fast_path_matches_fallback(style):
    mx.random.seed(0)
    q = mx.random.normal((2, 3, 4, 10)).astype(mx.float32)
    k = mx.random.normal((2, 2, 4, 10)).astype(mx.float32)
    position_ids = _position_ids()
    kwargs = {"dim": 8, "base": 10000, "mrope_section": [2, 1, 1], "style": style}

    rotary = MRoPERotaryEmbedding(**kwargs)
    fast = rotary.apply_rotary(q, k, position_ids)

    fallback = MRoPERotaryEmbedding(**kwargs)
    fallback.fused_apply = False
    expected = fallback.apply_rotary(q, k, position_ids)

    _assert_pair_close(fast, expected)
    _assert_pair_close((fast[0][..., 8:], fast[1][..., 8:]), (q[..., 8:], k[..., 8:]))


def test_sectioned_mrope_requires_three_sections():
    q = mx.zeros((1, 1, 2, 8))
    k = mx.zeros((1, 1, 2, 8))
    cos = mx.zeros((3, 1, 2, 8))
    sin = mx.zeros((3, 1, 2, 8))

    with pytest.raises(ValueError, match="exactly 3 sections"):
        _disable_metal_fast_path(
            lambda: apply_multimodal_rotary_pos_emb(
                q, k, cos, sin, mrope_section=[2, 2], style="sectioned_half_split"
            )
        )


@pytest.mark.parametrize(
    ("style", "expected_selector"),
    [
        ("chunked", [0, 0, 1, 1, 2, 2]),
        ("interleaved", [0, 1, 2, 0, 1, 2]),
        ("split_select", [0, 0, 1, 1, 2, 2]),
    ],
)
def test_selected_frequency_fast_path_matches_layout_helper(style, expected_selector):
    mx.random.seed(3)
    position_ids = _position_ids(batch=2, seq_len=4)
    mrope_section = [2, 2, 2]
    inv_freq = mx.random.normal((sum(mrope_section),)).astype(mx.float32)
    position_selector = mrope_position_selector(style, mrope_section, inv_freq.shape[0])
    assert position_selector.tolist() == expected_selector

    fast = compute_mrope_frequencies(
        position_ids,
        inv_freq,
        mrope_section,
        style=style,
        position_selector=position_selector,
    )
    freqs = position_ids.astype(mx.float32)[..., None] * inv_freq
    layout = apply_mrope_frequency_layout(freqs, mrope_section, style=style)

    mx.eval(fast, layout)
    assert _max_diff(fast, layout) < 1e-4


def _build_on_worker(factory):
    """Build on one thread, use on another, as the server does."""
    with ThreadPoolExecutor(max_workers=1) as loader:
        rope = loader.submit(factory).result()

    def use():
        return mx.eval(rope(mx.ones((1, 2, 4, 8))))

    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(use).result()


def test_yarn_rope_runs_on_a_thread_it_was_not_built_on():
    _build_on_worker(lambda: YarnRoPE(dims=8, traditional=False, base=10000.0))


def test_deepseekocr_yarn_rope_runs_on_a_thread_it_was_not_built_on():
    from mlx_vlm.models.deepseekocr.language import DeepseekV2YarnRotaryEmbedding

    _build_on_worker(lambda: DeepseekV2YarnRotaryEmbedding(dim=8, scaling_factor=4.0))


# Weight quantization

# FP8 weights


def _source_fp8_pair(rows=130, cols=160):
    values = mx.random.uniform(low=-4, high=4, shape=(rows, cols))
    weight = mx.to_fp8(values)
    scales = mx.array([[0.00017, 0.00023], [0.00031, 0.00041]], dtype=mx.bfloat16)
    return weight, scales


@pytest.mark.parametrize("family", ["bailing_hybrid", "mimo_v2_flash"])
def test_block_fp8_checkpoint_sanitization(family):
    from mlx_vlm.tests.test_models import DATA

    module = importlib.import_module("mlx_vlm.models." + family)
    config = module.ModelConfig.from_dict(copy.deepcopy(DATA["dense"][family]))
    model = module.Model(config)
    weight, scale_inv = _source_fp8_pair()
    key = "model.layers.0.mlp.gate_proj.weight"
    sanitized = model.sanitize({key: weight, key + "_scale_inv": scale_inv})
    output_key = "language_model." + key
    assert sanitized.keys() == {output_key}
    scales = mx.repeat(mx.repeat(scale_inv, 128, axis=0), 128, axis=1)
    expected = (
        mx.from_fp8(weight, dtype=mx.bfloat16)
        * scales[: weight.shape[0], : weight.shape[1]]
    )
    assert sanitized[output_key].dtype == mx.bfloat16
    assert mx.array_equal(sanitized[output_key], expected).item()
    assert mx.array_equal(model.sanitize(dict(sanitized))[output_key], expected).item()


def test_fp8_reconstruction_requantizes_to_native_mxfp8():
    weight, scale_inv = _source_fp8_pair()
    restored = _dequantize_fp8_weight(weight, scale_inv)

    decoded = mx.from_fp8(weight, dtype=mx.bfloat16)
    expanded_scales = mx.repeat(mx.repeat(scale_inv, 128, axis=0), 128, axis=1)[
        : weight.shape[0], : weight.shape[1]
    ]
    direct_restored = decoded * expanded_scales
    expected_weight, expected_scales = mx.quantize(
        direct_restored, group_size=32, bits=8, mode="mxfp8"
    )

    actual_weight, actual_scales = _quantize_fp8_weight(weight, scale_inv)
    mx.eval(
        restored,
        direct_restored,
        expected_weight,
        expected_scales,
        actual_weight,
        actual_scales,
    )

    assert mx.array_equal(restored, direct_restored).item()
    assert mx.array_equal(actual_weight, expected_weight).item()
    assert mx.array_equal(actual_scales, expected_scales).item()
    assert actual_weight.dtype == mx.uint32
    assert actual_weight.shape == (130, 40)
    assert actual_scales.dtype == mx.uint8
    assert actual_scales.shape == (130, 5)


# One-bit weights


def _pack_bits(bits: np.ndarray) -> mx.array:
    packed = np.zeros((*bits.shape[:-1], bits.shape[-1] // 32), dtype=np.uint32)
    for shift in range(32):
        packed |= bits[..., shift::32].astype(np.uint32) << shift
    return mx.array(packed)


@pytest.mark.parametrize(
    "group,input_dims,output_dims,shape,seed",
    [
        *[(group, 512, 7, (2, 9, 512), 71 + group) for group in (32, 64, 128)],
        (64, 128, 128, (1, 128), 117),
    ],
    ids=["prompt-32", "prompt-64", "prompt-128", "wide-decode"],
)
def test_one_bit_matmul_matches_dense(group, input_dims, output_dims, shape, seed):
    rng = np.random.default_rng(seed)
    weight = _pack_bits(
        rng.integers(0, 2, size=(output_dims, input_dims), dtype=np.uint32)
    )
    scales, biases = [
        mx.array(rng.normal(size=(output_dims, input_dims // group)).astype(np.float32))
        for _ in range(2)
    ]
    x = mx.array(rng.normal(size=shape).astype(np.float32))
    out = one_bit_quantized_matmul(x, weight, scales, biases, group_size=group)
    reference = x @ dequantize_one_bit(weight, scales, biases, group).T
    mx.eval(out, reference)
    assert out.shape == (*shape[:-1], output_dims)
    assert mx.allclose(out, reference, rtol=1e-5, atol=1e-4).item()


@contextmanager
def _cpu_without_metal_kernel(kernel):
    # A Metal kernel can still run inside a CPU stream on a Mac.
    error = AssertionError(f"{kernel} called on CPU")
    with mx.stream(mx.cpu), patch(kernel, side_effect=error):
        yield


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("words", [0, 2, 3, 4])
@pytest.mark.parametrize("single", [False, True])
def test_llguidance_mask_on_cpu(dtype, words, single):
    from mlx_vlm.structured import _apply_llguidance_mask

    rng = np.random.default_rng(0)
    mask = rng.integers(0, 2**32, (2, words), dtype=np.uint32)
    if words:
        mask[:, 0] |= np.uint32(1 << 31)
    values = np.arange(140, dtype=np.float32).reshape(2, 70)
    expected = np.full_like(values, -np.inf)
    for b in range(2):
        for t in range(70):
            if t // 32 < words and (int(mask[b, t // 32]) >> (t % 32)) & 1:
                expected[b, t] = values[b, t]
    if single:
        values, mask, expected = values[0], mask[0], expected[:1]

    with _cpu_without_metal_kernel("mlx_vlm.structured._LLGUIDANCE_MASK_KERNEL"):
        logits = mx.array(values, dtype)
        packed = mx.array(mask.view(np.int32))
        output = _apply_llguidance_mask(logits, packed)
        assert output.dtype == dtype
        np.testing.assert_array_equal(np.array(output.astype(mx.float32)), expected)

    if words and mx.metal.is_available():
        with mx.stream(mx.gpu):
            metal = _apply_llguidance_mask(logits, packed)
            assert mx.array_equal(output, metal).item()


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("shape", [(2, 64), (2, 3, 64)])
@pytest.mark.parametrize("invert", [False, True])
def test_bitlinear_on_cpu(dtype, shape, invert):
    from mlx_vlm.models.bitnet.bitlinear import BitLinear

    rng = np.random.default_rng(1)
    packed = rng.integers(0, 256, (2, 64), dtype=np.uint8)
    weights = np.concatenate(
        [((packed >> (2 * i)) & 3).astype(np.float32) - 1 for i in range(4)]
    )
    values = rng.integers(-4, 5, shape).astype(np.float32)
    expected = (values @ weights.T) * (0.5 if invert else 2) + np.arange(8)

    with _cpu_without_metal_kernel("mlx_vlm.models.bitnet.bitlinear._bitlinear_kernel"):
        layer = BitLinear(64, 8, bias=True, invert_weight_scales=invert)
        layer.weight = mx.array(packed)
        layer.weight_scale = mx.array([2.0], dtype)
        layer.bias = mx.arange(8, dtype=dtype)
        x = mx.array(values, dtype)
        output = layer(x)
        assert output.dtype == dtype
        np.testing.assert_array_equal(np.array(output.astype(mx.float32)), expected)

    if mx.metal.is_available():
        with mx.stream(mx.gpu):
            assert mx.array_equal(output, layer(x)).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_bitlinear_inverted_scale_rounds_before_multiply(dtype):
    from mlx_vlm.models.bitnet.bitlinear import BitLinear

    with _cpu_without_metal_kernel("mlx_vlm.models.bitnet.bitlinear._bitlinear_kernel"):
        layer = BitLinear(4, 4, bias=False, invert_weight_scales=True)
        layer.weight = mx.full((1, 4), 0xAA, dtype=mx.uint8)  # Four rows of +1.
        layer.weight_scale = mx.array([3.0], dtype)
        x = mx.array([[1, 1, 1, 2]], dtype)
        # Rounding 1/3 before multiplying by 5 differs from rounding 5/3.
        reciprocal = mx.array(1 / 3, dtype).item()
        expected = mx.full((1, 4), 5 * reciprocal, dtype=dtype)
        assert mx.array_equal(layer(x), expected).item()

    if mx.metal.is_available():
        with mx.stream(mx.gpu):
            assert mx.array_equal(layer(x), expected).item()


def test_one_bit_linear_applies_output_bias():
    layer = OneBitLinear(64, 3, bias=True, group_size=64)
    layer.weight = _pack_bits(np.ones((3, 64), dtype=np.uint32))
    layer.scales = mx.ones((3, 1))
    layer.biases = mx.zeros((3, 1))
    layer.bias = mx.array([1.0, 2.0, 3.0])
    x = mx.ones((2, 64))

    out = layer(x)
    mx.eval(out)

    assert mx.array_equal(out, mx.array([[65.0, 66.0, 67.0]] * 2)).item()


def test_one_bit_embedding_lookup_and_linear_projection():
    embedding = OneBitEmbedding(3, 64, group_size=64)
    codes = np.stack([np.zeros(64, dtype=np.uint32), np.ones(64, dtype=np.uint32)] * 2)[
        :3
    ]
    embedding.weight = _pack_bits(codes)
    embedding.scales = mx.ones((3, 1)) * 2
    embedding.biases = mx.ones((3, 1)) * -1

    lookup = embedding(mx.array([0, 1]))
    projection = embedding.as_linear(mx.ones((1, 64)))
    mx.eval(lookup, projection)

    assert mx.array_equal(lookup[0], mx.full((64,), -1.0)).item()
    assert mx.array_equal(lookup[1], mx.full((64,), 1.0)).item()
    assert mx.array_equal(projection, mx.array([[-64.0, 64.0, -64.0]])).item()


def test_replace_one_bit_checkpoint_modules_only():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(64, 8, bias=False)
            self.unquantized = nn.Linear(64, 8, bias=False)
            self.embedding = nn.Embedding(16, 64)

    model = Model()
    weights = {"proj.scales": mx.zeros((8, 1)), "embedding.scales": mx.zeros((16, 1))}
    replace_one_bit_modules(
        model, {"group_size": 64, "bits": 1, "mode": "affine"}, weights
    )

    assert isinstance(model.proj, OneBitLinear)
    assert isinstance(model.embedding, OneBitEmbedding)
    assert isinstance(model.unquantized, nn.Linear)


# Qwen4-Exp external PLE storage

_PLE_PREFIX = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards"


def _write_ple_checkpoint(path, shard_rows, quantization, width=160):
    path.mkdir()
    tensors = {"language_model.model.embed_tokens.weight": mx.zeros((4, 8))}
    config = {"text_config": {}, "quantization": {}}
    resident = []
    for shard, rows in enumerate(shard_rows):
        prefix = f"{_PLE_PREFIX}.{shard}"
        table = mx.random.normal(
            (rows, width), dtype=mx.bfloat16, key=mx.random.key(shard)
        )
        params = mx.quantize(table, **quantization)
        for name, tensor in zip(("weight", "scales", "biases"), params):
            tensors[f"{prefix}.{name}"] = tensor
        config["quantization"][prefix] = quantization
        resident.append(mx.dequantize(*params, **quantization))
    mx.save_safetensors(str(path / "model.safetensors"), tensors)
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors" for key in tensors}})
    )
    (path / "config.json").write_text(json.dumps(config))
    return mx.concatenate(resident)


@pytest.mark.parametrize(
    "shard_rows",
    [(5, 7), (8, 8), (5, 6), (7, 7)],
    ids=["per-head", "padded", "truncated", "partial-padding"],
)
def test_qwen4_external_ple_vocab_size(tmp_path, shard_rows):
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpNGramEmbedding

    source, view = tmp_path / "source", tmp_path / "view"
    quantization = {"bits": 4, "group_size": 32, "mode": "affine"}
    resident = _write_ple_checkpoint(source, shard_rows, quantization, width=32)
    prepare_external_ple_model(source, view)
    config = SimpleNamespace(
        ngram_size=2,
        heads_per_ngram=2,
        ngram_vocab_size_base=5,
        make_ngram_vocab_size_divisible_by=8,
        vocab_size=32,
        seed=1234,
        eos_token_id=2,
        ple_storage={"manifest": view / "ple-store.json"},
    )
    # The two prime head sizes are 5 and 7. Native shards pad the total to 16.
    if sum(shard_rows) not in (12, 16):
        with pytest.raises(ValueError, match="external PLE row count"):
            Qwen4ExpNGramEmbedding(config, 64, layer_idx=1, ple_layer_index=0)
        return
    embedding = Qwen4ExpNGramEmbedding(config, 64, layer_idx=1, ple_layer_index=0)
    ids = mx.array([0, 4, 5, 11])
    assert mx.array_equal(embedding.ngram_embedding(ids), resident[ids])


@pytest.mark.parametrize("layout", ["safetensors_ranges", "interleaved_q4"])
@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize(
    ("group_size", "width"),
    [(32, 160), (64, 128), (64, 2048), (128, 256), (128, 128)],
    ids=["group-32", "group-64", "group-64-wide", "group-128", "single-group"],
)
def test_qwen4_exp_external_ple_matches_resident_dequantization(
    tmp_path, bits, layout, group_size, width
):
    quantization = {"bits": bits, "group_size": group_size, "mode": "affine"}
    resident = _write_ple_checkpoint(
        tmp_path / "source", (5, 11), quantization, width=width
    )
    if layout == "safetensors_ranges":
        prepare_external_ple_model(tmp_path / "source", tmp_path / "view")
        manifest_path = tmp_path / "view" / "ple-store.json"
        view_config = json.loads((tmp_path / "view" / "config.json").read_text())
        assert view_config["quantization"] == {}
    else:
        manifest_path = tmp_path / "store" / "ple-store.json"
        materialize_interleaved_ple_store(tmp_path / "source", manifest_path)
    manifest = json.loads(manifest_path.read_text())
    row_bytes = width * bits // 8 + 2 * (width // group_size) * 2
    assert manifest["layout"] == layout
    assert manifest["quantization"] == quantization
    assert manifest["row_width"] == width
    assert manifest.get("row_stride", row_bytes) == row_bytes

    store = QuantizedMMapNGramEmbedding(manifest_path, cache_rows=8)
    # Rows 4 and 5 straddle the shard boundary; repeated IDs hit the cache.
    ids = np.array([[15, 4, 5, 4], [0, 10, 15, 7]])
    expected = np.asarray(resident.astype(mx.float32))[ids]
    for _ in range(2):
        actual = store(ids)
        mx.eval(actual)
        np.testing.assert_array_equal(np.asarray(actual.astype(mx.float32)), expected)
    assert store.stats.cache_misses == 6
    assert store.stats.bytes_read == 6 * row_bytes


@pytest.mark.parametrize(
    "prepare", [build_quantized_ple_manifest, materialize_interleaved_ple_store]
)
def test_qwen4_exp_external_ple_rejects_48_wide_nvfp4_rows(tmp_path, prepare):
    quantization = {"bits": 4, "group_size": 16, "mode": "nvfp4"}
    source = tmp_path / "source"
    _write_ple_checkpoint(source, (4,), quantization, width=48)
    manifest_path = tmp_path / "store" / "ple-store.json"

    with pytest.raises(ValueError, match="row_width divisible by 32"):
        prepare(source, manifest_path)

    assert not manifest_path.exists()


def test_qwen4_exp_external_ple_rejects_unsupported_quantization(tmp_path):
    # Every affine group MLX produces is readable; the store has no mxfp4 layout.
    quantization = {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    _write_ple_checkpoint(tmp_path / "source", (4,), quantization, width=160)
    manifest_path = tmp_path / "output" / "ple-store.json"

    with pytest.raises(ValueError, match="unsupported PLE quantization"):
        build_quantized_ple_manifest(tmp_path / "source", manifest_path)

    assert not manifest_path.exists()


@pytest.mark.parametrize("claimed_group", [16, 256])
def test_qwen4_exp_external_ple_rejects_unsupported_group_size(tmp_path, claimed_group):
    # Groups outside 32, 64, and 128 stay rejected after the allow-list widened.
    quantization = {"bits": 4, "group_size": 32, "mode": "affine"}
    _write_ple_checkpoint(tmp_path / "source", (4,), quantization, width=160)
    config_path = tmp_path / "source" / "config.json"
    config = json.loads(config_path.read_text())
    config["quantization"][f"{_PLE_PREFIX}.0"]["group_size"] = claimed_group
    config_path.write_text(json.dumps(config))
    manifest_path = tmp_path / "output" / "ple-store.json"

    with pytest.raises(ValueError, match="unsupported PLE quantization"):
        build_quantized_ple_manifest(tmp_path / "source", manifest_path)

    assert not manifest_path.exists()


@pytest.mark.parametrize(
    "actual_bits, claimed_bits, width",
    [(4, 5, 160), (8, 4, 160), (6, 5, 128)],
)
def test_qwen4_exp_external_ple_rejects_mislabeled_bits(
    tmp_path, actual_bits, claimed_bits, width
):
    quantization = {"bits": actual_bits, "group_size": 32, "mode": "affine"}
    _write_ple_checkpoint(tmp_path / "source", (4,), quantization, width=width)
    config_path = tmp_path / "source" / "config.json"
    config = json.loads(config_path.read_text())
    config["quantization"][f"{_PLE_PREFIX}.0"]["bits"] = claimed_bits
    config_path.write_text(json.dumps(config))
    manifest_path = tmp_path / "output" / "ple-store.json"

    with pytest.raises(ValueError, match="invalid shape layout"):
        build_quantized_ple_manifest(tmp_path / "source", manifest_path)

    assert not manifest_path.exists()


@pytest.mark.parametrize(
    ("actual_group", "claimed_group", "width"),
    [(32, 64, 160), (32, 64, 128), (64, 128, 256), (64, 32, 128)],
    ids=["indivisible-width", "scales-shape", "scales-shape-256", "reverse-shape"],
)
def test_qwen4_exp_external_ple_rejects_mislabeled_group_size(
    tmp_path, actual_group, claimed_group, width
):
    quantization = {"bits": 4, "group_size": actual_group, "mode": "affine"}
    _write_ple_checkpoint(tmp_path / "source", (4,), quantization, width=width)
    config_path = tmp_path / "source" / "config.json"
    config = json.loads(config_path.read_text())
    config["quantization"][f"{_PLE_PREFIX}.0"]["group_size"] = claimed_group
    config_path.write_text(json.dumps(config))
    manifest_path = tmp_path / "output" / "ple-store.json"

    with pytest.raises(ValueError, match="invalid shape layout"):
        build_quantized_ple_manifest(tmp_path / "source", manifest_path)

    assert not manifest_path.exists()


def test_qwen4_exp_external_ple_rejects_mixed_shard_quantization(tmp_path):
    quantization = {"bits": 5, "group_size": 32, "mode": "affine"}
    _write_ple_checkpoint(tmp_path / "source", (4, 4), quantization)
    config_path = tmp_path / "source" / "config.json"
    config = json.loads(config_path.read_text())
    config["quantization"][f"{_PLE_PREFIX}.1"]["bits"] = 4
    config_path.write_text(json.dumps(config))
    manifest_path = tmp_path / "output" / "ple-store.json"

    with pytest.raises(ValueError, match="same quantization"):
        build_quantized_ple_manifest(tmp_path / "source", manifest_path)

    assert not manifest_path.exists()


def test_qwen4_exp_external_ple_rejects_mixed_shard_group_size(tmp_path):
    quantization = {"bits": 4, "group_size": 32, "mode": "affine"}
    _write_ple_checkpoint(tmp_path / "source", (4, 4), quantization, width=128)
    config_path = tmp_path / "source" / "config.json"
    config = json.loads(config_path.read_text())
    config["quantization"][f"{_PLE_PREFIX}.1"]["group_size"] = 64
    config_path.write_text(json.dumps(config))
    manifest_path = tmp_path / "output" / "ple-store.json"

    with pytest.raises(ValueError, match="same quantization"):
        build_quantized_ple_manifest(tmp_path / "source", manifest_path)

    assert not manifest_path.exists()


@pytest.mark.parametrize("layout", ["safetensors_ranges", "interleaved_q4"])
def test_qwen4_exp_external_ple_reader_rejects_mismatched_bits(tmp_path, layout):
    quantization = {"bits": 5, "group_size": 32, "mode": "affine"}
    _write_ple_checkpoint(tmp_path / "source", (4,), quantization)
    manifest_path = tmp_path / "store" / "ple-store.json"
    if layout == "safetensors_ranges":
        build_quantized_ple_manifest(tmp_path / "source", manifest_path)
    else:
        materialize_interleaved_ple_store(tmp_path / "source", manifest_path)
    manifest = json.loads(manifest_path.read_text())
    manifest["quantization"]["bits"] = 6
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="does not match row"):
        QuantizedMMapNGramEmbedding(manifest_path)


@pytest.mark.parametrize("layout", ["safetensors_ranges", "interleaved_q4"])
def test_qwen4_exp_external_ple_reader_rejects_mismatched_group_size(tmp_path, layout):
    quantization = {"bits": 4, "group_size": 64, "mode": "affine"}
    _write_ple_checkpoint(tmp_path / "source", (4,), quantization, width=128)
    manifest_path = tmp_path / "store" / "ple-store.json"
    if layout == "safetensors_ranges":
        build_quantized_ple_manifest(tmp_path / "source", manifest_path)
    else:
        materialize_interleaved_ple_store(tmp_path / "source", manifest_path)
    manifest = json.loads(manifest_path.read_text())
    manifest["quantization"]["group_size"] = 32
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="does not match"):
        QuantizedMMapNGramEmbedding(manifest_path)


# Loading and utility contracts

# General utilities


@pytest.mark.parametrize(
    "config",
    [
        {"quant_method": method, "quant_algo": algo}
        for method, algo in [
            ("modelopt", "NVFP4"),
            ("modelopt", "NVFP4_AWQ"),
            ("modelopt", "W4A16_NVFP4"),
            ("modelopt_mixed", "NVFP4"),
        ]
    ]
    + [
        {
            "quant_method": "fp8",
            "quant_algo": "MIXED_PRECISION",
            "moe_quant_algo": "NVFP4",
        }
    ],
)
def test_transform_modelopt_nvfp4_weights(config):
    weights = _nvfp4_weights() | {"layer.bias": mx.ones((2,))}

    transformed, quantization = _transform_modelopt_nvfp4_weights(weights, config)

    assert transformed["layer.weight"].dtype == mx.uint32
    assert transformed["layer.weight"].shape == (2, 4)
    assert mx.array_equal(transformed["layer.scales"], weights["layer.weight_scale"])
    assert transformed["layer.weight_scale_2"].item() == 0.5
    assert mx.array_equal(transformed["layer.bias"], weights["layer.bias"])
    assert "layer.weight_scale" not in transformed
    assert "layer.input_scale" not in transformed
    assert quantization == {"group_size": 16, "bits": 4, "mode": "nvfp4"}


def test_transform_modelopt_nvfp4_awq_zeroes_nan_scale_blocks(caplog):
    weights = _nvfp4_weights()
    weights["layer.weight_scale"] = mx.array([[127, 126], [255, 56]], mx.uint8)
    weights["layer.pre_quant_scale"] = mx.linspace(0.25, 2.0, 32)
    transformed, _ = _transform_modelopt_nvfp4_weights(
        weights, {"quant_method": "modelopt", "quant_algo": "NVFP4_AWQ"}
    )

    assert transformed["layer.scales"].tolist() == [[0, 126], [0, 56]]
    assert weights["layer.weight_scale"].tolist() == [[127, 126], [255, 56]]
    assert mx.array_equal(
        transformed["layer.pre_quant_scale"], weights["layer.pre_quant_scale"]
    ).item()
    decoded = mx.dequantize(
        transformed["layer.weight"], transformed["layer.scales"], mode="nvfp4"
    )
    assert mx.all(mx.isfinite(decoded)).item()
    assert mx.array_equal(decoded[:, :16], mx.zeros((2, 16))).item()
    assert "Zeroing 2 NaN NVFP4 AWQ block scales for layer" in caplog.text


@pytest.mark.parametrize("moe_quant_algo", [None, "MXFP4"])
def test_transform_modelopt_leaves_other_fp8_exports_unchanged(moe_quant_algo):
    weights = _nvfp4_weights()
    transformed, quantization = _transform_modelopt_nvfp4_weights(
        weights,
        {
            "quant_method": "fp8",
            "quant_algo": "MIXED_PRECISION",
            "moe_quant_algo": moe_quant_algo,
        },
    )
    assert transformed is weights
    assert quantization is None


@pytest.mark.parametrize(
    "family, expert_mode, scale_fmt",
    [
        ("deepseek_v4", "nvfp4", "ue8m0"),
        ("deepseek_v41", "nvfp4", "ue8m0"),
        ("deepseek_v4", "mxfp4", "ue8m0"),
        ("deepseek_v4", "mxfp4", "e8m0"),
    ],
)
def test_deepseek_mixed_fp8_fp4_strict_load(tmp_path, family, expert_mode, scale_fmt):
    module = importlib.import_module(f"mlx_vlm.models.{family}")
    config = module.ModelConfig.from_dict(
        dict(
            model_type=family,
            vocab_size=128,
            hidden_size=128,
            moe_intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            n_routed_experts=2,
            n_shared_experts=1,
            num_experts_per_tok=2,
            q_lora_rank=128,
            qk_rope_head_dim=32,
            head_dim=128,
            o_groups=2,
            o_lora_rank=64,
            compress_ratios=[0],
            num_hash_layers=0,
            engram_layer_ids=[],
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            vision_num_layers=0,
            vision_n_layers=1 if family == "deepseek_v4" else 0,
            vision_dim=8,
            vision_n_heads=2,
            vision_inter_dim=12,
            vision_patch_size=2,
            vision_downsample_ratio=2,
            hc_mult=2,
            hc_sinkhorn_iters=2,
        )
    )
    mx.random.seed(42)
    reference = module.Model(config)
    expected_weights = dict(tree_flatten(reference.parameters()))
    raw = {}
    for key, value in list(expected_weights.items()):
        source_key = (
            key.removeprefix("language_model.") if family == "deepseek_v4" else key
        )
        if ".switch_mlp." in key:
            root, projection = key.removesuffix(".weight").split(".switch_mlp.")
            root = root.removeprefix("language_model.").removeprefix("model.")
            name = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}[projection]
            decoded = []
            for e in range(2):
                factor = mx.array(
                    0.137 + e * 0.211 if expert_mode == "nvfp4" else 1.0, mx.float32
                )
                packed, scales = mx.quantize(value[e] / factor, mode=expert_mode)
                prefix = f"{root}.experts.{e}.{name}"
                if expert_mode == "nvfp4":
                    raw[prefix + ".weight"] = packed.view(mx.uint8)
                    raw[prefix + ".weight_scale"] = scales
                    raw[prefix + ".weight_scale_2"] = factor
                else:
                    # Released DeepSeek-V4 packs two FP4 values per signed byte.
                    raw[prefix + ".weight"] = packed.view(mx.int8)
                    raw[prefix + ".scale"] = scales
                decoded.append(mx.dequantize(packed, scales, mode=expert_mode) * factor)
            expected_weights[key] = mx.stack(decoded)
        elif (
            source_key.startswith("model.")
            and key.endswith(".weight")
            and (".attn.w" in key or ".ffn.shared_experts." in key)
        ):
            shape = value.shape
            encoded = mx.to_fp8(value.reshape(-1, shape[-1]))
            prefix = source_key.removesuffix(".weight")
            raw[prefix + ".weight"] = encoded
            block = 128 if family == "deepseek_v4" else 32
            raw[prefix + ".scale"] = mx.full(
                (encoded.shape[0] // block, encoded.shape[1] // block), 127, mx.uint8
            )
            expected_weights[key] = mx.from_fp8(encoded, dtype=mx.bfloat16).reshape(
                shape
            )
        else:
            raw[source_key] = value

    saved_config = asdict(config)
    saved_config["quantization_config"] = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "weight_block_size": [128, 128] if family == "deepseek_v4" else [32, 32],
        "scale_fmt": scale_fmt,
    }
    if expert_mode == "nvfp4":
        saved_config["quantization_config"].update(
            quant_algo="MIXED_PRECISION", moe_quant_algo="NVFP4"
        )
    else:
        saved_config["expert_dtype"] = "fp4"
    (tmp_path / "config.json").write_text(json.dumps(saved_config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), raw)
    loaded = load_model(tmp_path, strict=True, lazy=False)
    expert = loaded.layers[0].ffn.switch_mlp.gate_proj
    assert expert.mode == expert_mode
    if expert_mode == "nvfp4":
        assert isinstance(expert, ScaledQuantizedSwitchLinear)
        assert expert.group_size == 16
        assert mx.allclose(expert.global_scale, mx.array([0.137, 0.348])).item()
    else:
        assert expert.group_size == 32
        assert expert.bits == 4
    if family == "deepseek_v4":
        assert loaded.layers[0].attn.wq_a.mode == "mxfp8"
        assert loaded.layers[0].ffn.shared_experts.gate_proj.mode == "mxfp8"
        for key, value in tree_flatten(loaded.vision.parameters()):
            assert mx.array_equal(value, expected_weights["vision." + key]).item()
    reference.load_weights(list(expected_weights.items()))
    tokens = mx.array([[0, 42, 1]])
    expected = reference(tokens).logits
    actual = loaded(tokens).logits
    assert mx.all(mx.isfinite(actual)).item()
    assert mx.allclose(actual, expected, atol=2e-5, rtol=2e-4).item()


def _nvfp4_weights():
    return {
        "layer.weight": mx.arange(32, dtype=mx.uint8).reshape(2, 16),
        "layer.weight_scale": mx.array([[56, 64], [72, 80]], dtype=mx.uint8),
        "layer.weight_scale_2": mx.array(0.5, dtype=mx.float32),
        "layer.input_scale": mx.array(0.25, dtype=mx.float32),
    }


def test_transform_modelopt_fp8_block_scales():
    values = mx.arange(256 * 256).reshape(256, 256) % 17 - 8
    packed = mx.to_fp8(values.astype(mx.float32))
    scales = mx.array([0.25, 0.5, 1.0, 2.0]).reshape(2, 1, 2, 1)
    expected = (values.reshape(2, 128, 2, 128) * scales).reshape(256, 256)
    weights, _ = _transform_modelopt_nvfp4_weights(
        {"linear.weight": packed, "linear.weight_scale": scales},
        {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
    )
    assert set(weights) == {"linear.weight"}
    np.testing.assert_array_equal(
        np.array(weights["linear.weight"].astype(mx.float32)), np.array(expected)
    )


def test_transform_modelopt_mixed_nvfp4_fp8_weights():
    weights = {
        "experts.weight": mx.arange(32, dtype=mx.uint8).reshape(2, 16),
        "experts.weight_scale": mx.array([[56, 64], [72, 80]], dtype=mx.uint8),
        "experts.weight_scale_2": mx.array(0.5, dtype=mx.float32),
        "experts.input_scale": mx.array(0.25, dtype=mx.float32),
        "attention.weight": mx.array([[56, 64], [68, 72]], dtype=mx.uint8),
        "attention.weight_scale": mx.array([0.5, 0.25], dtype=mx.bfloat16),
        "attention.input_scale": mx.array(0.125, dtype=mx.float32),
    }

    transformed, quantization = _transform_modelopt_nvfp4_weights(
        weights, {"quant_method": "modelopt_mixed", "quant_algo": "MIXED_PRECISION"}
    )

    assert transformed["experts.weight"].dtype == mx.uint32
    assert transformed["experts.scales"].dtype == mx.uint8
    assert transformed["attention.weight"].dtype == mx.bfloat16
    assert transformed["attention.weight"].tolist() == [[0.5, 1.0], [0.75, 1.0]]
    assert transformed["experts.weight_scale_2"].item() == 0.5
    assert not any(
        key.endswith((".weight_scale", ".input_scale")) for key in transformed
    )
    assert quantization == {"group_size": 16, "bits": 4, "mode": "nvfp4"}


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("shape", [(1, 64), (2, 3, 64)])
@pytest.mark.parametrize("scale_name", ["weight_scale_2", "weight_global_scale"])
@pytest.mark.parametrize("pre_quant_scale", [False, True])
def test_scaled_nvfp4_linear_matches_reference(
    dtype, bias, shape, scale_name, pre_quant_scale
):
    model = nn.Module()
    model.layer = nn.QuantizedLinear(64, 4, bias=bias, mode="nvfp4")
    global_scale = mx.array(
        14400 if scale_name == "weight_global_scale" else 0.00012715657, mx.float32
    )
    block_scales = mx.array([[56, 64, 72, 80], [120] * 4] * 2, mx.uint8)
    weights = {
        "layer.weight": mx.full((4, 8), 0x77777777, mx.uint32),
        "layer.scales": block_scales,
        f"layer.{scale_name}": global_scale,
    }
    if bias:
        weights["layer.bias"] = mx.array([0.25, -0.5, 1.0, -2.0], dtype)
    if pre_quant_scale:
        weights["layer.pre_quant_scale"] = mx.linspace(0.25, 2.0, 64).astype(dtype)
    replace_scaled_quantized_linears(model, weights)
    model.load_weights(list(weights.items()))
    x = mx.linspace(0.1, 1.7, np.prod(shape)).reshape(shape).astype(dtype)
    decoded_scales = mx.array([[1, 2, 4, 8], [256] * 4] * 2, mx.float32)
    reference_weight = mx.repeat(decoded_scales, 16, axis=-1) * 6
    if scale_name == "weight_global_scale":
        reference_weight /= global_scale
    else:
        reference_weight *= global_scale
    scaled_x = x.astype(mx.float32)
    if pre_quant_scale:
        scaled_x *= weights["layer.pre_quant_scale"].astype(mx.float32)
    expected = (scaled_x @ reference_weight.T).astype(dtype)
    if bias:
        expected += weights["layer.bias"]
    actual = model.layer(x)
    mx.eval(actual, expected)
    assert actual.dtype == dtype
    assert mx.all(mx.isfinite(actual)).item()
    assert mx.allclose(actual, expected, atol=1e-5, rtol=1e-5).item()
    assert mx.array_equal(model.layer.scales, block_scales).item()
    assert not tree_flatten(model.trainable_parameters())


def test_scaled_nvfp4_rejects_conflicting_scale_conventions():
    model = nn.Module()
    model.layer = nn.QuantizedLinear(64, 4, bias=False, mode="nvfp4")
    with pytest.raises(ValueError, match="Conflicting NVFP4 global scales: layer"):
        replace_scaled_quantized_linears(
            model,
            {
                "layer.weight_scale_2": mx.array(0.5),
                "layer.weight_global_scale": mx.array(2.0),
            },
        )


@pytest.mark.parametrize(
    "shape,dtype", [((63,), mx.float32), ((2, 64), mx.float32), ((64,), mx.uint8)]
)
def test_scaled_nvfp4_rejects_invalid_pre_quant_scale(shape, dtype):
    model = nn.Module()
    model.layer = nn.QuantizedLinear(64, 4, bias=False, mode="nvfp4")
    with pytest.raises(ValueError, match="Invalid NVFP4 pre-quant scale for layer"):
        replace_scaled_quantized_linears(
            model,
            {
                "layer.weight_scale_2": mx.array(0.5),
                "layer.pre_quant_scale": mx.ones(shape, dtype),
            },
        )


@pytest.mark.parametrize("activation_quantization", [False, True])
@pytest.mark.parametrize(
    "format", ["modelopt", "modelopt_awq", "nvfp4-pack-quantized", "mixed-precision"]
)
def test_nvfp4_global_scale_load_and_save(tmp_path, activation_quantization, format):
    class Model(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.layer = nn.Linear(64, 4, bias=False)

    architecture = SimpleNamespace(
        Model=Model,
        ModelConfig=SimpleNamespace(
            from_dict=lambda config: SimpleNamespace(model_type=config["model_type"])
        ),
    )
    weights = {
        "layer.weight": mx.full((4, 32), 0x22, mx.uint8),
        "layer.weight_scale": mx.full((4, 4), 120, mx.uint8),
        "layer.weight_scale_2": mx.array(0.00012715657, mx.float32),
        "layer.input_scale": mx.array(1.0, mx.float32),
    }
    config = {
        "model_type": "test_modelopt",
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    }
    is_modelopt = format.startswith("modelopt")
    if format == "modelopt_awq":
        config["quantization_config"]["quant_algo"] = "NVFP4_AWQ"
        weights["layer.pre_quant_scale"] = mx.repeat(
            mx.array([0.25, 0.5, 1.0, 2.0], mx.bfloat16), 16
        )
    if not is_modelopt:
        weights["layer.weight_packed"] = weights.pop("layer.weight")
        weights["layer.weight_global_scale"] = mx.array([14400], mx.bfloat16)
        weights["layer.input_global_scale"] = weights.pop("layer.input_scale")
        weights["layer.weight_shape"] = mx.array([4, 64])
        weights.pop("layer.weight_scale_2")
        config["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": format,
        }
    scale_name = "weight_scale_2" if is_modelopt else "weight_global_scale"
    other_scale = "weight_global_scale" if is_modelopt else "weight_scale_2"
    source_scale = weights[f"layer.{scale_name}"].astype(mx.float32).reshape(())
    factor = source_scale if is_modelopt else 1 / source_scale
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    with patch("mlx_vlm.utils.get_model_and_args", return_value=(architecture, "test")):
        model = load_model(tmp_path, quantize_activations=activation_quantization)
        assert isinstance(model.layer, ScaledQuantizedLinear)
        assert model.layer._quantize_activations == activation_quantization
        x = mx.full((2, 3, 64), 6.0, mx.bfloat16)
        expected = mx.full((2, 3, 4), 6 * 64 * 256 * factor.item())
        if format == "modelopt_awq":
            expected *= weights["layer.pre_quant_scale"].astype(mx.float32).mean()
        assert other_scale not in model.layer
        assert model.layer[scale_name].dtype == mx.float32
        assert mx.array_equal(model.layer[scale_name], source_scale).item()
        assert mx.allclose(model.layer(x), expected, atol=0.01, rtol=0.01).item()

        config["quantization"] = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
        config["quantization_config"] = config["quantization"]
        (tmp_path / "config.json").write_text(json.dumps(config))
        mx.save_safetensors(
            str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
        )
        restored = load_model(tmp_path, quantize_activations=activation_quantization)
        assert other_scale not in restored.layer
        assert mx.array_equal(restored.layer[scale_name], source_scale).item()
        assert mx.array_equal(restored.layer.weight, model.layer.weight).item()
        if format == "modelopt_awq":
            assert mx.array_equal(
                restored.layer.pre_quant_scale, weights["layer.pre_quant_scale"]
            ).item()
        assert mx.array_equal(
            restored.layer.scales, weights["layer.weight_scale"]
        ).item()
        assert mx.array_equal(restored.layer(x), model.layer(x)).item()
        dequantize_model(restored)
        assert isinstance(restored.layer, nn.Linear)
        assert mx.allclose(restored.layer(x), expected, atol=0.01, rtol=0.01).item()


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("sorted_indices", [False, True])
@pytest.mark.parametrize("scale_name", ["weight_scale_2", "weight_global_scale"])
@pytest.mark.parametrize("pre_quant_scale", [False, True])
def test_scaled_nvfp4_experts_preserve_individual_scales(
    dtype, sorted_indices, scale_name, pre_quant_scale
):
    model = nn.Module()
    model.layer = QuantizedSwitchLinear(
        64, 4, 2, bias=False, group_size=16, mode="nvfp4"
    )
    scales = mx.array(
        (
            [14400, 9600]
            if scale_name == "weight_global_scale"
            else [0.00012715657, 0.000333]
        ),
        mx.float32,
    )
    weights = {
        "layer.weight": mx.full((2, 4, 8), 0x22222222, mx.uint32),
        "layer.scales": mx.full((2, 4, 4), 120, mx.uint8),
        f"layer.{scale_name}": scales,
    }
    if pre_quant_scale:
        weights["layer.pre_quant_scale"] = mx.stack(
            [mx.linspace(0.25, 1.0, 64), mx.linspace(1.0, 3.0, 64)]
        ).astype(dtype)
    replace_scaled_quantized_linears(model, weights)
    model.load_weights(list(weights.items()))
    assert isinstance(model.layer, ScaledQuantizedSwitchLinear)
    indices = mx.array([[0, 0], [1, 1]] if sorted_indices else [[1, 0], [0, 1]])
    x = mx.ones((2, 1, 1, 64), dtype)
    expected = (
        64 * 256 / scales[indices]
        if scale_name == "weight_global_scale"
        else 64 * 256 * scales[indices]
    )
    if pre_quant_scale:
        expected *= (
            weights["layer.pre_quant_scale"].astype(mx.float32).mean(-1)[indices]
        )
    expected = mx.broadcast_to(expected[..., None, None], (2, 2, 1, 4))
    assert mx.allclose(
        model.layer(x, indices, sorted_indices=sorted_indices),
        expected.astype(dtype),
        atol=1e-5,
        rtol=1e-5,
    ).item()
    dequantize_model(model)
    assert mx.allclose(model.layer(x, indices), expected, atol=1e-5, rtol=1e-5).item()


def _expert_test_weights(prefix, format, shape, scale):
    if format == "bf16":
        return {prefix + ".weight": mx.ones(shape, mx.bfloat16)}
    packed = mx.full((*shape[:-1], shape[-1] // 8), 0x22222222, mx.uint32)
    block = mx.full((*shape[:-1], shape[-1] // 16), 56, mx.uint8)
    weights = {prefix + ".weight": packed, prefix + ".scales": block}
    if format == "affine":
        weights[prefix + ".scales"] = mx.ones((*shape[:-1], shape[-1] // 32))
        weights[prefix + ".biases"] = -weights[prefix + ".scales"]
    elif format in {
        "modelopt",
        "nvfp4-pack-quantized",
        "mixed-precision",
        "native-global",
    }:
        scale = mx.array(scale, mx.float32)
        scale_name = "weight_scale_2" if format == "modelopt" else "weight_global_scale"
        weights[prefix + "." + scale_name] = (
            scale if format == "modelopt" else 1 / scale
        )
        if format != "native-global":
            weights[
                prefix + (".weight" if format == "modelopt" else ".weight_packed")
            ] = weights.pop(prefix + ".weight").view(mx.uint8)
            weights[prefix + ".weight_scale"] = weights.pop(prefix + ".scales")
    return weights


def _transform_expert_test_weights(weights, format):
    if format == "modelopt":
        return _transform_modelopt_nvfp4_weights(
            weights, {"quant_method": "modelopt", "quant_algo": "NVFP4"}
        )[0]
    config = (
        {"quant_method": "compressed-tensors", "format": format}
        if format in {"nvfp4-pack-quantized", "mixed-precision"}
        else None
    )
    return _transform_compressed_tensors_weights(weights, config)[0]


def _assert_expert_projection(weights, prefix, expected, format):
    rows, dims = expected.shape[-2:]
    dense = expected.ndim == 2
    model = nn.Module()
    if format == "bf16":
        model.layer = (
            nn.Linear(dims, rows, bias=False)
            if dense
            else SwitchLinear(dims, rows, expected.shape[0], bias=False)
        )
    else:
        options = dict(
            bias=False,
            group_size=32 if format == "affine" else 16,
            mode="affine" if format == "affine" else "nvfp4",
        )
        model.layer = (
            nn.QuantizedLinear(dims, rows, **options)
            if dense
            else QuantizedSwitchLinear(dims, rows, expected.shape[0], **options)
        )
    tensors = {
        "layer" + k[len(prefix) :]: v
        for k, v in weights.items()
        if k.startswith(prefix + ".")
    }
    replace_scaled_quantized_linears(model, tensors)
    model.load_weights(list(tensors.items()))
    if format not in {"bf16", "affine"}:
        assert mx.all(model.layer.scales == 56).item()
    inputs = mx.arange(2 * dims).reshape(2, dims).astype(mx.float32) / (2 * dims)
    if dense:
        actual, reference = model.layer(inputs), inputs @ expected.T
    else:
        indices = mx.stack(
            [mx.arange(expected.shape[0])[::-1], mx.arange(expected.shape[0])]
        )
        inputs = inputs[:, None, None]
        actual = model.layer(inputs, indices)
        reference = mx.gather_mm(inputs, expected.swapaxes(-1, -2), rhs_indices=indices)
    assert mx.allclose(actual, reference, atol=1e-5).item(), prefix
    dequantize_model(model)
    assert mx.allclose(model.layer.weight, expected, atol=1e-6).item(), prefix


@pytest.mark.parametrize(
    "family,format",
    [
        (family, format)
        for formats, families in [
            (
                ("modelopt", "nvfp4-pack-quantized", "mixed-precision"),
                """afmoe deepseek_v2 deepseek_v3 deepseek_v32 deepseek_v4
                exaone_moe glm4_moe glm4_moe_lite glm5_next kimi_k3
                lfm2_moe llada2_moe minimax mixtral qwen3_moe qwen3_next
                qwen3_omni_moe qwen3_5_moe qwen3_5_moe_text qwen3_vl_moe
                qwen3_vl_moe_stacked qwen4_exp gemma4 gemma4_text hy_v4 step3p5""",
            ),
            (
                ("modelopt",),
                "deepseek_v41 kimi_vl mimo_v2_flash nemotron_h olmoe step3p7",
            ),
            (
                ("nvfp4-pack-quantized", "mixed-precision"),
                """bailing_moe cohere2_moe deepseek deepseek_vl_v2 glm4v_moe
                kimi_linear mellum llama4 mistral3 mistral_large3""",
            ),
        ]
        for family in families.split()
        for format in ("bf16", "affine", "native", *formats)
    ],
)
def test_nvfp4_expert_sanitize_load_and_infer(format, family):
    module_name = family if "." in family else family + ".language"
    if family == "qwen3_vl_moe_stacked":
        module_name = "qwen3_vl_moe.language"
    if family == "mistral_large3":
        module_name = "deepseek_v3.language"
    owner, method = "LanguageModel", "sanitize"
    if family in {"deepseek_v3", "deepseek_v32", "nemotron_h"}:
        owner = "Model"
    elif family in {"qwen3_5_moe", "qwen3_5_moe_text", "qwen4_exp", "gemma4"}:
        module_name, owner = family + "." + family, "Model"
        if family.endswith("_text"):
            method = "_stack_experts"
    cls = getattr(importlib.import_module(f"mlx_vlm.models.{module_name}"), owner)
    global_scales = format in {"modelopt", "nvfp4-pack-quantized", "mixed-precision"}
    args = SimpleNamespace(
        num_hidden_layers=1,
        num_layers=1,
        num_experts=2,
        n_routed_experts=2,
        num_local_experts=2,
        moe_num_experts=2,
        first_k_dense_replace=0,
        num_dense_layers=0,
        tie_word_embeddings=False,
        is_moe_layer=[True],
        vision_lora=False,
        oe_vocab_size_ratio=0,
        num_kv_shared_layers=0,
        ple_storage=False,
        vision_config=None,
    )
    args.text_config = args
    model = SimpleNamespace(
        args=args, config=args, norm_head=False, audio_tower=None, model_type="mistral4"
    )
    if family == "lfm2_moe":
        model._stack_experts = lambda weights: cls._stack_experts(model, weights)
    for key, class_name in [
        ("kimi_linear", "KimiSparseMoE"),
        ("kimi_k3", "KimiK3SparseMoE"),
        ("glm5_next", "Glm5NextMoE"),
    ]:
        if family == key:
            moe_cls = getattr(
                importlib.import_module(f"mlx_vlm.models.{module_name}"), class_name
            )
            model.layers = [
                SimpleNamespace(mlp=moe_cls.__new__(moe_cls), self_attn=None)
            ]
            model.model = SimpleNamespace(layers=model.layers)
    root = "model.layers.0.mlp"
    if family in {
        "deepseek_vl_v2",
        "glm4v_moe",
        "kimi_vl",
        "qwen3_5_moe_text",
        "llada2_moe",
        "glm5_next",
        "qwen3_vl_moe_stacked",
    }:
        root = "language_model." + root
    elif family == "qwen3_omni_moe":
        root = "thinker.language_model." + root
    elif family in {"qwen3_5_moe", "qwen4_exp", "qwen3_vl_moe"}:
        root = "model.language_model.layers.0.mlp"
    elif family == "gemma4":
        root = "model.language_model.layers.0"
    elif family == "gemma4_text":
        root = "model.layers.0"
    elif family == "llama4":
        root = "language_model.model.layers.0.feed_forward"
    elif family == "mistral3":
        root = "language_model.model.layers.0.mlp"
    elif family == "mistral_large3":
        root = "layers.0"
    elif family == "lfm2_moe":
        root = "model.layers.0.feed_forward"
    elif family in {"mixtral", "minimax"}:
        root = "model.layers.0.block_sparse_moe"
    elif family == "nemotron_h":
        root = "backbone.layers.0.mixer"
    elif family == "deepseek_v4":
        root = "model.layers.0.ffn"
    elif family == "kimi_linear":
        root = "model.layers.0.block_sparse_moe"
    elif family == "kimi_k3":
        root = "language_model.model.layers.0.block_sparse_moe"
    elif family == "deepseek_v41":
        root = "model.layers.0.ffn"
    elif family in {"step3p5", "step3p7"}:
        root = "model.layers.0.moe"
    projections = ("gate_proj", "down_proj", "up_proj")
    source_projections = projections
    expert_prefix = "experts"
    if family in {
        "mixtral",
        "minimax",
        "deepseek_v4",
        "deepseek_v41",
        "kimi_linear",
        "kimi_k3",
        "lfm2_moe",
        "mistral_large3",
    }:
        source_projections = ("w1", "w2", "w3")
    elif family == "nemotron_h":
        projections, source_projections = ("fc1", "fc2"), ("up_proj", "down_proj")
    raw, reference = {}, {}
    experts = 2
    for projection, name in enumerate(projections):
        scales = []
        for expert in range(experts):
            prefix = f"{root}.{expert_prefix}.{expert}.{source_projections[projection]}"
            scale = 0.137 * (expert + 1) * (projection + 1) if global_scales else 1.0
            scales.append(scale)
            raw.update(_expert_test_weights(prefix, format, (4, 64), scale))
        reference[name] = mx.broadcast_to(
            mx.array(scales)[:, None, None], (experts, 4, 64)
        )
    if family in {"qwen3_vl_moe_stacked", "step3p5", "step3p7"}:
        for key in list(raw):
            if ".experts.0." in key:
                first = raw.pop(key)
                second = raw.pop(key.replace(".experts.0.", ".experts.1."))
                destination = key.replace(
                    ".experts.0.",
                    ".experts." if family == "qwen3_vl_moe_stacked" else ".",
                )
                raw[destination] = mx.stack([first, second])
    weights = _transform_expert_test_weights(raw, format)
    if family == "mistral_large3":
        wrapper = importlib.import_module(
            "mlx_vlm.models.mistral_large3.mistral_large3"
        ).Model
        mapper = wrapper.__new__(wrapper)
        weights = {mapper._map_language_key(k): v for k, v in weights.items()}
    if family == "qwen3_vl_moe":
        wrapper = importlib.import_module(
            "mlx_vlm.models.qwen3_vl_moe.qwen3_vl_moe"
        ).Model
        weights = wrapper.sanitize(model, weights)
    if family == "deepseek_v41":
        sanitized = importlib.import_module(
            f"mlx_vlm.models.{module_name}"
        ).sanitize_moe_weights(weights, root, experts)
    else:
        sanitized = getattr(cls, method)(model, weights)

    if family == "hy_v4":
        reference["gate_up_proj"] = mx.concatenate(
            [reference.pop("gate_proj"), reference.pop("up_proj")], axis=1
        )
    weight_keys = [key for key in sanitized if key.endswith(".weight")]
    assert len(weight_keys) == len(reference)
    tensor_count = (
        1 if format == "bf16" else 3 if global_scales or format == "affine" else 2
    )
    assert len(sanitized) == len(weight_keys) * tensor_count
    for key in weight_keys:
        prefix = key.removesuffix(".weight")
        expected = reference[prefix.rsplit(".", 1)[-1]]
        assert sanitized[key].shape == (
            2,
            expected.shape[1],
            64 if format == "bf16" else 8,
        )
        _assert_expert_projection(sanitized, prefix, expected, format)


@pytest.mark.parametrize(
    "family",
    [
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen4_exp",
        "gemma4",
        "gemma4_text",
        "llama4",
        "mistral3",
    ],
)
@pytest.mark.parametrize(
    "format,layout",
    [
        ("bf16", "scalar"),
        ("affine", "scalar"),
        ("native", "scalar"),
        ("modelopt", "scalar"),
        ("modelopt", "expert"),
        ("nvfp4-pack-quantized", "scalar"),
        ("nvfp4-pack-quantized", "expert"),
        ("mixed-precision", "expert"),
        ("native-global", "row"),
    ],
)
def test_nvfp4_fused_expert_sanitize(family, format, layout):
    module_name, owner, method = family + ".language", "LanguageModel", "sanitize"
    if family in {
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen4_exp",
        "gemma4",
    }:
        module_name, owner = family + "." + family, "Model"
        if family == "qwen3_5_moe_text":
            method = "_stack_experts"
    cls = getattr(importlib.import_module(f"mlx_vlm.models.{module_name}"), owner)
    args = SimpleNamespace(
        num_hidden_layers=1,
        num_experts=2,
        num_local_experts=2,
        tie_word_embeddings=False,
        use_moe=True,
        num_kv_shared_layers=0,
        ple_storage=False,
        vision_config=None,
        n_routed_experts=2,
    )
    args.text_config = args
    model = SimpleNamespace(
        args=args, config=args, audio_tower=None, model_type="mistral4"
    )
    root = "model.layers.0.mlp.experts"
    gate, down = "gate_up_proj", "down_proj"
    if family in {"qwen3_5_moe", "qwen4_exp"}:
        root = "model.language_model.layers.0.mlp.experts"
    elif family in {"qwen3_5_moe_text", "gemma4"}:
        root = "language_model.model.layers.0.mlp.experts"
    elif family == "llama4":
        root = "language_model.model.layers.0.feed_forward.experts"
    elif family == "mistral3":
        root = "language_model.model.layers.0.mlp.experts"
    has_global = format in {
        "modelopt",
        "nvfp4-pack-quantized",
        "mixed-precision",
        "native-global",
    }
    raw, references = {}, {}
    for name, rows in [(gate, 8), (down, 4)]:
        prefix = f"{root}.{name}"
        factor = (
            mx.array(0.137)
            if layout == "scalar"
            else (
                mx.array([0.137, 0.319])
                if layout == "expert"
                else mx.arange(2 * rows).reshape(2, rows) * 0.07 + 0.137
            )
        )
        factors = (
            mx.full((2, rows), factor.item())
            if layout == "scalar"
            else (
                mx.broadcast_to(factor[:, None], (2, rows))
                if layout == "expert"
                else factor
            )
        )
        references[name] = mx.broadcast_to(
            (factors if has_global else mx.ones((2, rows)))[..., None], (2, rows, 64)
        )
        raw.update(_expert_test_weights(prefix, format, (2, rows, 64), factor))
    weights = _transform_expert_test_weights(raw, format)
    sanitized = getattr(cls, method)(model, weights)
    gate_weight = references[gate]
    references = {
        "gate_proj": gate_weight[:, :4],
        "up_proj": gate_weight[:, 4:],
        "down_proj": references[down],
    }
    weight_keys = [key for key in sanitized if key.endswith(".weight")]
    assert len(weight_keys) == 3
    assert len(sanitized) == 3 * (
        1 if format == "bf16" else 3 if format == "affine" or has_global else 2
    )
    for key in weight_keys:
        prefix = key.removesuffix(".weight")
        expected = references[prefix.rsplit(".", 1)[-1]]
        _assert_expert_projection(sanitized, prefix, expected, format)


@pytest.mark.parametrize(
    "family,format",
    [
        (family, format)
        for family in ("hy_v4", "glm5_next", "minimax_m3_vl", "diffusion_gemma")
        for format in (
            "bf16",
            "affine",
            "native",
            "modelopt",
            "nvfp4-pack-quantized",
            "mixed-precision",
        )
        if family != "minimax_m3_vl"
        or format not in {"nvfp4-pack-quantized", "mixed-precision"}
    ],
)
def test_nvfp4_expert_fusion_preserves_distinct_scales(family, format):
    module = importlib.import_module(
        f"mlx_vlm.models.{family}."
        + (family if family in {"minimax_m3_vl", "diffusion_gemma"} else "language")
    )
    args = SimpleNamespace(
        num_hidden_layers=1,
        num_experts=2,
        vision_config=None,
        n_routed_experts=2,
        num_local_experts=2,
        n_shared_experts=1,
        intermediate_size=4,
        shared_intermediate_size=4,
        pack_shared_expert=True,
    )
    args.text_config = args
    model = SimpleNamespace(args=args, config=args)
    root = "model.layers.0.mlp"
    if family == "diffusion_gemma":
        root = "model.decoder.layers.0"
        model.model = SimpleNamespace(encoder=SimpleNamespace(vision_tower=None))
    if family == "glm5_next":
        root = "language_model." + root
        model.layers = [
            SimpleNamespace(
                mlp=module.Glm5NextMoE.__new__(module.Glm5NextMoE), self_attn=None
            )
        ]
    elif family == "minimax_m3_vl":
        root = "language_model.model.layers.0.block_sparse_moe"
    raw, references = {}, {}
    has_global = format in {"modelopt", "nvfp4-pack-quantized", "mixed-precision"}
    for i, name in enumerate(("gate_proj", "up_proj", "down_proj")):
        targets = (
            [None]
            if family == "glm5_next"
            else [0, 1, None] if family == "minimax_m3_vl" else [0, 1]
        )
        values = []
        for e in targets:
            factor = (
                0.137 + 0.211 * i + 0.319 * (2 if e is None else e)
                if has_global
                else 1.0
            )
            values.append(mx.full((4, 64), factor))
            projection = (
                name
                if e is None or family == "diffusion_gemma"
                else ("w1", "w3", "w2")[i]
            )
            prefix = (
                f"{root}.shared_experts.{projection}"
                if e is None
                else f"{root}.experts.{e}.{projection}"
            )
            raw.update(_expert_test_weights(prefix, format, (4, 64), factor))
        references[name] = values[0] if family == "glm5_next" else mx.stack(values)
    weights = _transform_expert_test_weights(raw, format)
    if family == "hy_v4":
        stacked = {}
        for key in list(weights):
            if ".experts.0." in key:
                first = weights.pop(key)
                second = weights.pop(key.replace(".experts.0.", ".experts.1."))
                key = key.replace(".experts.0.", ".switch_mlp.")
                for source, target in [
                    ("w1", "gate_proj"),
                    ("w3", "up_proj"),
                    ("w2", "down_proj"),
                ]:
                    key = key.replace("." + source + ".", "." + target + ".")
                stacked[key] = mx.stack([first, second])
        weights = module.Model.sanitize(model, stacked)
    elif family == "glm5_next":
        weights = module.LanguageModel.sanitize(model, weights)
    elif family == "diffusion_gemma":
        weights = module.Model.sanitize(model, weights)
    else:
        module._sanitize_moe_weights(weights, args)
    references["gate_up_proj"] = mx.concatenate(
        [references.pop("gate_proj"), references.pop("up_proj")], axis=-2
    )
    weight_keys = [k for k in weights if k.endswith(".weight")]
    assert len(weight_keys) == 2
    for key in weight_keys:
        prefix = key.removesuffix(".weight")
        expected = references[prefix.rsplit(".", 1)[-1]]
        _assert_expert_projection(weights, prefix, expected, format)


@pytest.mark.parametrize("format", ["native", "modelopt", "nvfp4-pack-quantized"])
@pytest.mark.parametrize("split_fused", [False, True])
def test_laguna_nvfp4_load_fused_scales_and_reload(tmp_path, format, split_fused):
    from mlx_vlm.models import laguna

    config = laguna.ModelConfig(
        model_type="laguna",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        num_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    mx.random.seed(42)
    model = laguna.Model(config)
    nn.quantize(
        model,
        group_size=16,
        bits=4,
        mode="nvfp4",
        class_predicate=lambda p, m: hasattr(m, "to_quantized")
        and ".mlp." in p
        and ".gate." not in p,
    )
    weights = dict(tree_flatten(model.parameters()))
    raw = {k: v for k, v in weights.items() if not k.endswith(".scales")}
    reference = dict(raw)
    scale_name = "weight_scale_2" if format == "modelopt" else "weight_global_scale"

    def export_projection(prefix, packed, scales, factor):
        if format == "native":
            raw[prefix + ".weight"] = packed
            raw[prefix + ".scales"] = scales
            return mx.dequantize(packed, scales, group_size=16, bits=4, mode="nvfp4")
        weight_suffix = ".weight" if format == "modelopt" else ".weight_packed"
        raw[prefix + weight_suffix] = packed.view(mx.uint8)
        raw[prefix + ".weight_scale"] = scales
        scale = mx.array(factor if format == "modelopt" else 1 / factor, mx.float32)
        raw[prefix + "." + scale_name] = scale
        decoded = mx.dequantize(packed, scales, group_size=16, bits=4, mode="nvfp4")
        return decoded * scale if format == "modelopt" else decoded / scale

    for key, scales in weights.items():
        if not key.endswith(".scales"):
            continue
        prefix = key.removesuffix(".scales")
        packed = raw.pop(prefix + ".weight")
        if packed.ndim == 2:
            reference[prefix + ".weight"] = export_projection(
                prefix, packed, scales, 0.137
            )
            continue
        root, projection = prefix.split(".switch_mlp.")
        projections = (
            ("gate_proj", "up_proj") if projection == "gate_up_proj" else (projection,)
        )
        experts = []
        for e in range(2):
            parts = []
            for i, name in enumerate(projections):
                rows = slice(i * 64, (i + 1) * 64)
                parts.append(
                    export_projection(
                        f"{root}.experts.{e}.{name}",
                        packed[e, rows],
                        scales[e, rows],
                        0.137 + 0.113 * e + 0.217 * i,
                    )
                )
            experts.append(mx.concatenate(parts, axis=0))
        reference[prefix + ".weight"] = mx.stack(experts)

    reference_model = laguna.Model(config)
    reference_model.load_weights(list(reference.items()))
    saved_config = asdict(config)
    quantization = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    if format == "native":
        saved_config["quantization"] = quantization
    else:
        saved_config.pop("quantization")
        saved_config["quantization_config"] = (
            {"quant_method": "modelopt", "quant_algo": "NVFP4"}
            if format == "modelopt"
            else {"quant_method": "compressed-tensors", "format": format}
        )
    (tmp_path / "config.json").write_text(json.dumps(saved_config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), raw)
    loaded = load_model(tmp_path)
    tokens = mx.array([[1, 2, 3, 4]])
    expected = reference_model(tokens).logits
    actual = loaded(tokens).logits
    assert mx.allclose(actual, expected, atol=2e-5, rtol=2e-4).item()
    fused = loaded.language_model.model.layers[1].mlp.switch_mlp.gate_up_proj
    if format != "native":
        assert fused[scale_name].shape == (2, 128)
        assert not mx.array_equal(
            fused[scale_name][:, :64], fused[scale_name][:, 64:]
        ).item()
    assert mx.array_equal(
        fused.scales,
        weights["language_model.model.layers.1.mlp.switch_mlp.gate_up_proj.scales"],
    ).item()
    saved_config["quantization"] = saved_config["quantization_config"] = quantization
    (tmp_path / "config.json").write_text(json.dumps(saved_config))
    saved_weights = dict(tree_flatten(loaded.parameters()))
    if split_fused:
        for key in list(saved_weights):
            if ".gate_up_proj." not in key:
                continue
            value = saved_weights.pop(key)
            for i, name in enumerate(("gate_proj", "up_proj")):
                part = value[:, i * 64 : (i + 1) * 64]
                if key.endswith(scale_name):
                    part = part[:, 0]
                saved_weights[key.replace("gate_up_proj", name)] = part
    mx.save_safetensors(str(tmp_path / "model.safetensors"), saved_weights)
    restored = load_model(tmp_path)
    assert mx.array_equal(restored(tokens).logits, actual).item()
    dequantize_model(restored)
    assert mx.allclose(restored(tokens).logits, expected, atol=2e-5, rtol=2e-4).item()


@pytest.mark.parametrize(
    "width, group, mode, predicate, expected_group, expected_bits, expected_mode, selected",
    [
        (64, 64, "affine", None, 64, 4, "affine", (True, True)),
        (160, 64, "affine", {"fallback_group_size": 32}, 32, 4, "affine", (True, True)),
        (160, 16, "nvfp4", {"fallback_group_size": 32}, 16, 4, "nvfp4", (True, True)),
        (
            128,
            16,
            "nvfp4",
            {"group_size": 64, "bits": 8},
            64,
            8,
            "affine",
            (True, True),
        ),
        (
            128,
            32,
            "mxfp4",
            {"group_size": 64, "bits": 8},
            64,
            8,
            "affine",
            (True, True),
        ),
        (
            96,
            64,
            "affine",
            {"group_size": 32, "bits": 8},
            64,
            4,
            "affine",
            (False, False),
        ),
        (64, 32, "mxfp4", None, 32, 4, "mxfp4", (True, True)),
        (64, 64, "affine", "skip_vision", 64, 4, "affine", (True, False)),
    ],
    ids=[
        "basic",
        "fallback-group",
        "native-group",
        "nvfp4-affine-override",
        "mxfp4-affine-override",
        "incompatible-group",
        "mxfp4",
        "skip-vision",
    ],
)
def test_quantize_module(
    width,
    group,
    mode,
    predicate,
    expected_group,
    expected_bits,
    expected_mode,
    selected,
):
    from mlx_vlm.quant_utils import quantize_model

    module = nn.Module()
    module.language_model = nn.Linear(width, width)
    module.vision_model = nn.Linear(width, width)
    kwargs = {}
    if predicate is not None:
        kwargs["quant_predicate"] = (
            (lambda path, _: "vision_model" not in path)
            if predicate == "skip_vision"
            else (lambda *_: predicate)
        )
    _, config = quantize_model(
        module, {}, group_size=group, bits=4, mode=mode, **kwargs
    )
    defaults = dict(group_size=group, bits=4, mode=mode)
    assert {k: config["quantization"][k] for k in defaults} == defaults
    for name, enabled in zip(("language_model", "vision_model"), selected):
        layer = getattr(module, name)
        assert hasattr(layer, "scales") == enabled
        if enabled:
            assert (layer.group_size, layer.bits, layer.mode) == (
                expected_group,
                expected_bits,
                expected_mode,
            )
            assert layer.scales.shape == (width, width // expected_group)
            if isinstance(predicate, dict):
                expected = {"group_size": expected_group, "bits": expected_bits}
                if "fallback_group_size" in predicate:
                    expected["mode"] = expected_mode
                assert config["quantization"][name] == expected
    if not isinstance(predicate, dict) or not any(selected):
        assert config["quantization"] == defaults


@pytest.mark.parametrize("kind", ["linear", "embedding", "switch", "multi"])
@pytest.mark.parametrize("selection", ["legacy", "skip", "same", "default", "override"])
def test_quantize_existing_module(kind, selection):
    from mlx_vlm.models.mla import MultiLinear
    from mlx_vlm.models.switch_layers import SwitchLinear
    from mlx_vlm.quant_utils import quantize_model

    mxfp8 = dict(group_size=32, bits=8, mode="mxfp8")
    affine4 = dict(group_size=64, bits=4, mode="affine")
    projection = {
        "linear": lambda: nn.Linear(64, 32),
        "embedding": lambda: nn.Embedding(32, 64),
        "switch": lambda: SwitchLinear(64, 32, 2),
        "multi": lambda: MultiLinear(64, 32, 2),
    }[kind]().to_quantized(**mxfp8)
    before = mx.dequantize(projection.weight, projection.scales, **mxfp8)
    requested = mxfp8 if selection == "override" else affine4

    def predicate(path, module, *, quantization):
        assert path == "projection"
        assert quantization == requested
        return {
            "skip": False,
            "same": mxfp8,
            "default": True,
            # Dict overrides use affine mode when no mode is specified.
            "override": {"group_size": 64, "bits": 4},
        }[selection]

    if selection == "legacy":
        predicate = lambda path, module: True
    model = nn.Module()
    model.projection = projection
    _, config = quantize_model(
        model,
        {"quantization": mxfp8},
        **requested,
        quant_predicate=predicate,
    )
    changed = selection in ("default", "override")
    expected_params = affine4 if changed else mxfp8
    actual_params = config["quantization"].get("projection", config["quantization"])
    assert {key: actual_params[key] for key in expected_params} == expected_params
    assert {
        key: getattr(model.projection, key) for key in expected_params
    } == expected_params
    if changed:
        for name, reference in zip(
            ("weight", "scales", "biases"), mx.quantize(before, **affine4)
        ):
            assert mx.array_equal(getattr(model.projection, name), reference).item()
        if "bias" in projection:
            assert mx.array_equal(model.projection.bias, projection.bias).item()
    else:
        assert model.projection is projection


def test_mixed_recipe_finds_lfm2_down_projection():
    from mlx_vlm.convert import mixed_quant_predicate_builder

    def block():
        b = nn.Module()
        b.self_attn = nn.Module()
        b.self_attn.v_proj = nn.Linear(64, 64)
        b.feed_forward = nn.Module()
        b.feed_forward.w1 = nn.Linear(64, 64)
        b.feed_forward.w2 = nn.Linear(64, 64)
        return b

    model = nn.Module()
    model.layers = [block() for _ in range(8)]
    predicate = mixed_quant_predicate_builder("mixed_4_6", model)
    modules = dict(model.named_modules())
    bits = {
        path: predicate(path, modules[path])["bits"]
        for path in modules
        if isinstance(modules[path], nn.Linear)
    }
    # Q4_K_M layout: v_proj and the down projection get more bits in these layers.
    more = {0, 3, 6, 7}
    for i in range(8):
        high = 6 if i in more else 4
        assert bits[f"layers.{i}.feed_forward.w2"] == high
        assert bits[f"layers.{i}.self_attn.v_proj"] == high
        assert bits[f"layers.{i}.feed_forward.w1"] == 4


def _fp8_conversion_case(family):
    from mlx_vlm.tests.test_models import model_case

    config = model_case(family.split("-")[0])["config"]
    if family.startswith("qwen3_5"):
        config["text_config"].update(hidden_size=128, intermediate_size=128)
        model = qwen35.Model(qwen35.ModelConfig.from_dict(config))
        weights = dict(tree_flatten(model.parameters()))
        key = "language_model.model.layers.0.mlp.gate_proj.weight"
        return config, weights, {key: key}, {}

    from mlx_vlm.models.ernie5_5_moe import Model, ModelConfig
    from mlx_vlm.models.ernie5_5_moe.echo import EchoWeights

    config.update(first_k_dense_replace=0, hybrid_mla_kv_lora_rank=64)
    model = Model(ModelConfig.from_dict(config))
    model.echo = EchoWeights(model.config)
    weights = {
        k: v.astype(mx.bfloat16) if model.cast_predicate(k) or "lm_head" in k else v
        for k, v in tree_flatten(model.parameters())
    }
    # Block 0 has BF16 experts; block 1 loads individual FP8 tensors into stacked
    # MXFP8 modules.
    source_keys = {}
    prefix = "language_model.model.layers.1.ffn."
    for source, native in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")):
        native_key = prefix + f"switch_mlp.{native}.weight"
        for expert, weight in enumerate(weights.pop(native_key)):
            source_key = (
                f"model.layers.1.block_sparse_moe.experts.{expert}.{source}.weight"
            )
            weights[source_key] = weight
            source_keys[source_key] = (native_key, expert)
    for source, native in (
        (
            "model.layers.0.self_attn.linear_q_down_proj.weight",
            "language_model.model.layers.0.attn.wq_a.weight",
        ),
        (
            "model.layers.1.block_sparse_moe.shared_experts.w1.weight",
            prefix + "shared_experts.gate_proj.weight",
        ),
        ("model.layers.2.e_proj.weight", "echo.e_proj.weight"),
        ("model.layers.2.h_proj.weight", "echo.h_proj.weight"),
    ):
        weights[source] = weights.pop(native)
        source_keys[source] = native
    # The fused MLA projection is restored before splitting its K/V layout.
    prefix = "language_model.model.layers.1.attn."
    k = weights.pop(prefix + "embed_q.weight").swapaxes(-1, -2)
    v = weights.pop(prefix + "unembed_out.weight")
    fused = mx.concatenate((k, v), axis=1).reshape(-1, 64)
    key = "model.layers.1.self_attn.kv_b_proj.weight"
    weights[key] = fused
    source_keys[key] = None
    preserved = {
        "language_model.lm_head.weight": weights["language_model.lm_head.weight"],
        "language_model.model.layers.0.ffn.gate.weight": weights[
            "language_model.model.layers.0.ffn.gate.weight"
        ],
        "language_model.model.layers.0.attn.compressor.wkv.weight": weights[
            "language_model.model.layers.0.attn.compressor.wkv.weight"
        ],
    }
    return config, weights, source_keys, preserved


@pytest.mark.parametrize(
    "family,q_bits,q_mode,quant_method",
    [
        ("qwen3_5", None, "affine", "rtn"),
        ("qwen3_5", 4, "affine", "rtn"),
        ("qwen3_5", 8, "mxfp8", "rtn"),
        ("qwen3_5-nvfp4_expert", None, "affine", "rtn"),
        ("qwen3_5-nvfp4_expert", 4, "affine", "rtn"),
        ("qwen3_5-nvfp4_expert-null_root_config", 4, "affine", "rtn"),
        ("qwen3_5-null_root_config", None, "affine", "rtn"),
        ("qwen3_5", None, "dequantize", "rtn"),
        ("ernie5_5_moe", None, "affine", "rtn"),
        ("ernie5_5_moe", 4, "affine", "rtn"),
        ("ernie5_5_moe", 8, "affine", "rtn"),
        ("ernie5_5_moe", 8, "mxfp8", "rtn"),
        ("ernie5_5_moe", 4, "mxfp4", "rtn"),
        ("ernie5_5_moe", 4, "nvfp4", "rtn"),
        ("ernie5_5_moe", 4, "affine", "qat"),
        ("ernie5_5_moe", 8, "affine", "qat"),
    ],
)
def test_convert_fp8_preserves_loaded_layout(
    tmp_path, family, q_bits, q_mode, quant_method
):
    from mlx_vlm.convert import convert

    mx.random.seed(55)
    config, weights, source_keys, preserved = _fp8_conversion_case(family)
    mxfp8 = dict(group_size=32, bits=8, mode="mxfp8")
    group_size = {"affine": 64, "mxfp4": 32, "nvfp4": 16, "mxfp8": 32}.get(q_mode)
    experts = dict(group_size=group_size, bits=4, mode=q_mode) if q_bits == 4 else mxfp8
    expected = {}
    if q_bits is not None and family == "ernie5_5_moe":
        for key, weight in weights.items():
            if ".switch_mlp." in key:
                expected[key] = (experts, mx.quantize(weight, **experts))
    for source_key, native_key in source_keys.items():
        weights[source_key] = mx.to_fp8(weights[source_key])
        rows, cols = weights[source_key].shape
        scales = mx.full(((rows + 127) // 128, (cols + 127) // 128), 1.3)
        weights[source_key + "_scale_inv"] = scales
        restored = (
            mx.from_fp8(weights[source_key], dtype=mx.bfloat16)
            * mx.repeat(mx.repeat(scales, 128, axis=0), 128, axis=1)[:rows, :cols]
        )
        quantized = mx.quantize(restored, **mxfp8)
        if native_key is None:
            fused = mx.dequantize(*quantized, **mxfp8).reshape(4, 24, 64)
            prefix = "language_model.model.layers.1.attn."
            preserved[prefix + "embed_q.weight"] = fused[:, :8].swapaxes(-1, -2)
            preserved[prefix + "unembed_out.weight"] = fused[:, 8:]
        else:
            params = mxfp8
            if q_bits == 4 and isinstance(native_key, tuple):
                params = experts
                quantized = mx.quantize(mx.dequantize(*quantized, **mxfp8), **params)
            expected[native_key] = (params, quantized)
    config["quantization_config"] = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "weight_block_size": [128, 128],
    }
    if family.startswith("qwen3_5-nvfp4_expert"):
        config["quantization_config"].update(moe_quant_algo="NVFP4", quant_algo="NVFP4")
        prefix = "language_model.model.layers.1.mlp.gate_proj"
        weights[prefix + ".weight"] = mx.full((128, 64), 0x22, mx.uint8)
        weights[prefix + ".weight_scale"] = mx.full((128, 8), 56, mx.uint8)
        weights[prefix + ".weight_scale_2"] = mx.array(0.5)
    if family.endswith("-null_root_config"):
        config["text_config"]["quantization_config"] = config["quantization_config"]
        config["quantization_config"] = None
    source, destination = tmp_path / "source", tmp_path / "converted"
    source.mkdir()
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    (source / "config.json").write_text(json.dumps(config))
    with patch("mlx_vlm.utils.load_processor", return_value=SimpleNamespace()):
        convert(
            str(source),
            str(destination),
            quantize=q_bits is not None,
            quant_method=quant_method,
            q_bits=q_bits,
            q_mode=q_mode,
            q_group_size=None,
            dequantize=q_mode == "dequantize",
        )
    config = json.loads((destination / "config.json").read_text())
    if q_mode == "dequantize":
        assert "quantization" not in config
        return
    assert "quant_method" not in (config["quantization_config"] or {})
    if family.startswith("qwen3_5-nvfp4_expert"):
        assert config["quantization_config"]["moe_quant_algo"] == "NVFP4"
    restored = load_model(destination)
    modules = dict(restored.named_modules())
    if q_bits is not None:
        exported = config["quantization"]
        for path, module in modules.items():
            if hasattr(module, "scales"):
                params = exported.get(path, exported)
                assert {k: params[k] for k in mxfp8} == {
                    k: getattr(module, k) for k in mxfp8
                }
    for key, (params, quantized) in expected.items():
        native_key, expert = key if isinstance(key, tuple) else (key, None)
        projection = modules[native_key.removesuffix(".weight")]
        assert {k: getattr(projection, k) for k in params} == params
        for name, reference in zip(("weight", "scales", "biases"), quantized):
            actual = getattr(projection, name)
            if expert is not None:
                actual = actual[expert]
            assert actual.dtype == reference.dtype
            assert mx.array_equal(actual, reference).item()
    parameters = dict(tree_flatten(restored.parameters()))
    for key, reference in preserved.items():
        assert parameters[key].dtype == reference.dtype
        assert mx.array_equal(parameters[key], reference).item()
    if family == "ernie5_5_moe":
        assert restored.language_model.lm_head.weight.dtype == mx.bfloat16
        assert mx.isfinite(restored(mx.array([[1, 2, 3]])).logits).all().item()
    if family == "qwen3_5" and q_bits is not None:
        # A second conversion must not reapply the first export's layer overrides.
        dense = tmp_path / "dense"
        with patch("mlx_vlm.utils.load_processor", return_value=SimpleNamespace()):
            convert(str(destination), str(dense), dequantize=True)
        reloaded = load_model(dense)
        dense_config = json.loads((dense / "config.json").read_text())
        assert "quantization" not in dense_config
        assert "quantization_config" not in dense_config
        assert not any(hasattr(m, "scales") for _, m in reloaded.named_modules())
        embedding = modules["language_model.model.embed_tokens"]
        expected_embedding = mx.dequantize(
            embedding.weight,
            embedding.scales,
            embedding.biases,
            embedding.group_size,
            embedding.bits,
            embedding.mode,
        )
        assert mx.array_equal(
            reloaded.language_model.model.embed_tokens.weight, expected_embedding
        ).item()


def test_convert_block_fp8_preserves_minimax_nvfp4_experts(tmp_path):
    from mlx_vlm.convert import convert
    from mlx_vlm.models.minimax_m3_vl import Model, ModelConfig
    from mlx_vlm.tests.test_models import model_case

    config = model_case("minimax_m3_vl")["config"]
    config["model_type"] = "minimax_m3_vl"
    config["text_config"].update(
        hidden_size=64,
        intermediate_size=64,
        shared_intermediate_size=64,
        sparse_attention_config={"use_sparse_attention": False},
    )
    config["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "moe_quant_algo": "NVFP4",
        "moe_quant_format": "nvfp4-pack-quantized",
    }
    model = Model(ModelConfig.from_dict(config))
    weights = dict(tree_flatten(model.parameters()))
    prefix = "language_model.model.layers.1.block_sparse_moe"
    shared = f"{prefix}.shared_experts.gate_proj"
    weights[f"{shared}.weight"] = mx.to_fp8(weights[f"{shared}.weight"])
    weights[f"{shared}.weight_scale_inv"] = mx.ones((1, 1))
    scales = mx.array([2.0, 3.0])
    for name in ("gate_proj", "up_proj", "down_proj"):
        weights[f"{prefix}.switch_mlp.{name}.weight_global_scale"] = scales

    source, destination = tmp_path / "source", tmp_path / "converted"
    source.mkdir()
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    (source / "config.json").write_text(json.dumps(config))
    with patch("mlx_vlm.utils.load_processor", return_value=SimpleNamespace()):
        convert(str(source), str(destination), quantize=True)

    restored = load_model(destination)
    metadata = json.loads((destination / "config.json").read_text())[
        "quantization_config"
    ]
    assert "quant_method" not in metadata
    assert metadata["moe_quant_format"] == "nvfp4-pack-quantized"
    moe = restored.layers[1].block_sparse_moe
    assert not moe.pack_shared_expert
    assert moe.shared_experts.gate_proj.mode == "mxfp8"
    expert = moe.switch_mlp.gate_proj
    assert isinstance(expert, ScaledQuantizedSwitchLinear)
    assert mx.array_equal(expert.global_scale, scales).item()
    assert restored.language_model.model.embed_tokens.mode == "affine"

    # Dequantization removes NVFP4 but leaves the shared expert separate.
    dense = tmp_path / "dense"
    with patch("mlx_vlm.utils.load_processor", return_value=SimpleNamespace()):
        convert(str(destination), str(dense), dequantize=True)
    dense_moe = load_model(dense).layers[1].block_sparse_moe
    assert not dense_moe.pack_shared_expert
    assert isinstance(dense_moe.switch_mlp.gate_proj, SwitchLinear)
    assert isinstance(dense_moe.shared_experts.gate_proj, nn.Linear)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("quantize", [False, True])
def test_convert_dtype_round_trip_preserves_cast_exclusions(tmp_path, dtype, quantize):
    from mlx_vlm.convert import convert
    from mlx_vlm.tests.test_models import model_case

    config = model_case("qwen3_5")["config"]
    config.update(dtype="bfloat16", torch_dtype="bfloat16")
    config["text_config"]["dtype"] = "bfloat16"
    config["vision_config"]["torch_dtype"] = "bfloat16"
    source = tmp_path / "source"
    source.mkdir()
    model = qwen35.Model(qwen35.ModelConfig.from_dict(config))
    original_weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(source / "model.safetensors"), original_weights)
    (source / "config.json").write_text(json.dumps(config))

    with patch("mlx_vlm.utils.load_processor", return_value=SimpleNamespace()):
        for attempt, options in enumerate((dict(dtype=dtype, quantize=quantize), {})):
            destination = tmp_path / f"converted-{attempt}"
            convert(str(source), str(destination), q_group_size=32, **options)
            exported = json.loads((destination / "config.json").read_text())
            assert exported["dtype"] == dtype
            assert "torch_dtype" not in exported
            assert exported["text_config"]["dtype"] == dtype
            assert exported["vision_config"]["torch_dtype"] == dtype
            weights = dict(tree_flatten(load_model(destination).parameters()))
            protected = [key for key in weights if key.endswith("A_log")]
            assert protected
            for key in protected:
                assert weights[key].dtype == mx.float32
                assert mx.array_equal(weights[key], original_weights[key]).item()
            assert weights["vision_tower.patch_embed.proj.weight"].dtype == getattr(
                mx, dtype
            )
            if quantize:
                assert exported["quantization"]["bits"] == 4
                assert any(weight.dtype == mx.uint32 for weight in weights.values())
            source = destination


@pytest.mark.parametrize(
    "model_type,quant_method,nested",
    [
        ("inkling2_loop", "modelopt", False),
        ("inkling2_loop", "fp8", False),
        ("inkling2_loop", "fp8", True),
        ("deepseek_v4", "modelopt", False),
    ],
)
def test_fetch_from_hub_quantization_export_exceptions(
    tmp_path, model_type, quant_method, nested
):
    from mlx_vlm.utils import fetch_from_hub

    native = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    model = SimpleNamespace(config=SimpleNamespace(quantization=native))
    source = {"quant_method": quant_method, "quant_algo": "NVFP4"}
    config = {"model_type": model_type, "quantization_config": source}
    if nested:
        config = {
            "model_type": model_type,
            "text_config": {"quantization_config": source},
        }
    if model_type == "inkling2_loop":
        model.quantization_from_metadata = lambda metadata: native
    with (
        patch("mlx_vlm.utils.load_model", return_value=model),
        patch("mlx_vlm.utils.load_config", return_value=config),
        patch("mlx_vlm.utils.load_processor", return_value=SimpleNamespace()),
    ):
        _, exported, _ = fetch_from_hub(
            tmp_path, export_quantization=model_type == "deepseek_v4"
        )

    # --dequantize keeps main's output: only Inkling 2's native ModelOpt metadata is exported.
    expected = (
        native if quant_method == "modelopt" and model_type == "inkling2_loop" else None
    )
    assert exported.get("quantization") == expected
    assert exported.get("quantization_config") == (
        expected or config.get("quantization_config")
    )


@pytest.mark.parametrize(
    "metadata,expected",
    [
        ({"dtype": "float16", "torch_dtype": "bfloat16"}, "float16"),
        ({"torch_dtype": "float16"}, "float16"),
        ({"text_config": {"dtype": "float16"}}, "float16"),
        ({"dtype": None, "torch_dtype": "float16"}, "float16"),
        ({}, None),
    ],
)
def test_convert_default_dtype_metadata(tmp_path, metadata, expected):
    conversion = importlib.import_module("mlx_vlm.convert")
    unchanged = {
        "audio_config": {"hidden_size": 8},
        "vision_config": None,
        "quantization": {"bits": 4, "dtype": "uint32"},
        "quantization_config": {"bits": 4, "dtype": "uint32"},
    }
    config = copy.deepcopy({**metadata, **unchanged})
    source, destination = tmp_path / "source", tmp_path / "converted"
    source.mkdir()
    with patch.object(
        conversion,
        "fetch_from_hub",
        return_value=(nn.Linear(4, 4), config, SimpleNamespace()),
    ):
        conversion.convert(str(source), str(destination))
    exported = json.loads((destination / "config.json").read_text())
    assert exported.get("dtype") == expected
    assert {key: exported[key] for key in unchanged} == unchanged
    weights = mx.load(str(destination / "model.safetensors"))
    assert {weight.dtype for weight in weights.values()} == {
        getattr(mx, expected or "float32")
    }


def test_convert_preserves_existing_deepseek_v4_quantization():
    config = {
        "model_type": "deepseek_v4",
        "quantization_config": {"quant_method": "fp8"},
    }
    existing_quantization = {
        "group_size": 64,
        "bits": 8,
        "mode": "affine",
        "language_model.model.layers.0.attn.wkv": {
            "group_size": 32,
            "bits": 8,
            "mode": "mxfp8",
        },
    }

    with patch(
        "mlx_vlm.models.deepseek_v4.language.make_quantization_config",
        return_value=existing_quantization,
    ):
        _preserve_existing_deepseek_v4_quantization(
            config, model=MagicMock(), q_group_size=64, q_bits=4, q_mode="affine"
        )

    assert config["quantization"] is config["quantization_config"]
    assert config["quantization"]["group_size"] == 64
    assert config["quantization"]["bits"] == 4
    assert config["quantization"]["mode"] == "affine"
    assert config["quantization"]["language_model.model.layers.0.attn.wkv"] == {
        "group_size": 32,
        "bits": 8,
        "mode": "mxfp8",
    }


@pytest.mark.parametrize("existing_output", [False, True])
@pytest.mark.parametrize("save_processor", [False, True])
def test_convert_readonly_metadata(tmp_path, existing_output, save_processor):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    conversion = importlib.import_module("mlx_vlm.convert")
    source, destination = tmp_path / "source", tmp_path / "converted"
    source.mkdir()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
        chat_template="{{ messages[0]['content'] }}",
    )
    tokenizer.save_pretrained(source)
    (source / "config.json").write_text("{}")
    (source / "processor.py").write_text("# Custom processor\n")
    (source / "assets").mkdir()
    (source / "assets" / "vocab.txt").write_text("hello\n")
    # Model snapshots link to immutable files in the shared Hub cache.
    blob = tmp_path / "tokenizer-blob"
    (source / "tokenizer.json").rename(blob)
    (source / "tokenizer.json").symlink_to(blob)
    originals = {}
    for file in source.rglob("*"):
        if file.is_file():
            originals[file.relative_to(source)] = file.read_bytes()
            file.chmod(0o444)
            if existing_output and (not save_processor or file.suffix != ".jinja"):
                output = destination / file.relative_to(source)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text("stale output")
                output.chmod(0o444)

    model = nn.Linear(4, 4)
    processor = tokenizer if save_processor else SimpleNamespace()
    with patch.object(
        conversion, "fetch_from_hub", return_value=(model, {}, processor)
    ):
        conversion.convert(str(source), str(destination))

    reloaded = PreTrainedTokenizerFast.from_pretrained(
        destination, local_files_only=True
    )
    assert reloaded.encode("hello") == tokenizer.encode("hello")
    assert reloaded.chat_template == tokenizer.chat_template
    assert (destination / "model.safetensors").is_file()
    for relative, contents in originals.items():
        original, output = source / relative, destination / relative
        assert original.read_bytes() == contents
        assert stat.S_IMODE(original.stat().st_mode) == 0o444
        assert output.stat().st_mode & stat.S_IWUSR
        assert not output.is_symlink()
    assert (destination / "assets" / "vocab.txt").read_text() == "hello\n"
    assert (source / "tokenizer.json").is_symlink()


def test_convert_keeps_source_tokenizer_json_pipeline(tmp_path):
    # #2496: Qwen3.5-family checkpoints name Qwen2Tokenizer, whose save_pretrained writes
    # Qwen2's pre-tokenizer regex (no \p{M}) and decoder flags over the checkpoint's own.
    from tokenizers import Regex, Tokenizer, decoders, pre_tokenizers, trainers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast, Qwen2Tokenizer

    conversion = importlib.import_module("mlx_vlm.convert")
    regex = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    text = "स्त्री"
    backend = Tokenizer(BPE())
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(regex), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel(
        add_prefix_space=False, trim_offsets=False, use_regex=False
    )
    # Merge the whole word into one token; the Qwen2 regex splits it before BPE runs.
    backend.train_from_iterator(
        [text],
        trainers.BpeTrainer(
            vocab_size=1000,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    source, destination = tmp_path / "source", tmp_path / "converted"
    PreTrainedTokenizerFast(tokenizer_object=backend).save_pretrained(source)
    (source / "config.json").write_text("{}")
    original = json.loads((source / "tokenizer.json").read_text())

    processor = Qwen2Tokenizer.from_pretrained(source)
    with patch.object(
        conversion, "fetch_from_hub", return_value=(nn.Linear(4, 4), {}, processor)
    ):
        conversion.convert(str(source), str(destination))

    exported = json.loads((destination / "tokenizer.json").read_text())
    assert exported["pre_tokenizer"] == original["pre_tokenizer"]
    assert exported["decoder"] == original["decoder"]
    expected = Tokenizer.from_file(str(source / "tokenizer.json")).encode(text).ids
    assert len(expected) == 1
    assert (
        Tokenizer.from_file(str(destination / "tokenizer.json")).encode(text).ids
        == expected
    )


@pytest.mark.parametrize("token_origin", ["config", "processor"])
def test_convert_preserves_loaded_added_tokens(tmp_path, token_origin):
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    conversion = importlib.import_module("mlx_vlm.convert")
    source, destination = tmp_path / "source", tmp_path / "converted"
    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
    )
    tokenizer.add_tokens([AddedToken("<existing>", normalized=False)])
    tokenizer.save_pretrained(source)
    (source / "config.json").write_text("{}")
    added_tokens = [
        AddedToken("<extra>", normalized=False, lstrip=True, rstrip=True),
        AddedToken("<special>", normalized=False, single_word=True, special=True),
    ]
    if token_origin == "config":
        # Legacy exports may store added tokens only in tokenizer_config.json.
        config_path = source / "tokenizer_config.json"
        config = json.loads(config_path.read_text())
        config["added_tokens_decoder"] = {
            str(len(tokenizer) + i): token.__getstate__()
            for i, token in enumerate(added_tokens)
        }
        config_path.write_text(json.dumps(config))

    processor = PreTrainedTokenizerFast.from_pretrained(source, local_files_only=True)
    if token_origin == "processor":
        processor.add_tokens(added_tokens)
    originals = {path.name: path.read_bytes() for path in source.iterdir()}
    expected_tokens = {
        token_id: token.__getstate__()
        for token_id, token in processor.added_tokens_decoder.items()
    }
    text = "hello <existing> <extra> <special>"
    expected_ids = processor.encode(text, add_special_tokens=False)
    assert expected_ids == [1, 2, 3, 4]

    with patch.object(
        conversion, "fetch_from_hub", return_value=(nn.Linear(4, 4), {}, processor)
    ):
        conversion.convert(str(source), str(destination))

    backend = Tokenizer.from_file(str(destination / "tokenizer.json"))
    assert backend.encode(text, add_special_tokens=False).ids == expected_ids
    assert {
        token_id: token.__getstate__()
        for token_id, token in backend.get_added_tokens_decoder().items()
    } == expected_tokens
    reloaded = PreTrainedTokenizerFast.from_pretrained(
        destination, local_files_only=True
    )
    assert reloaded.encode(text, add_special_tokens=False) == expected_ids
    assert {
        token_id: token.__getstate__()
        for token_id, token in reloaded.added_tokens_decoder.items()
    } == expected_tokens
    assert {path.name: path.read_bytes() for path in source.iterdir()} == originals


@pytest.mark.parametrize("alias", [False, True])
def test_convert_copy_rejects_same_file_without_modifying_source(tmp_path, alias):
    from mlx_vlm.convert import _copy_writable_file

    source = tmp_path / "tokenizer.json"
    source.write_text("original tokenizer")
    source.chmod(0o444)
    destination = source
    if alias:
        destination = tmp_path / "alias.json"
        destination.symlink_to(source)
    with pytest.raises(shutil.SameFileError):
        _copy_writable_file(source, destination)
    assert source.read_text() == "original tokenizer"
    assert stat.S_IMODE(source.stat().st_mode) == 0o444


def test_modelopt_mixed_drops_fp8_kv_cache_scales():
    """ModelOpt emits per-layer KV-cache scales that MLX has no parameter for.

    A real ``kv_cache_quant_algo: FP8`` export ships ``k_scale``/``v_scale`` on
    every full-attention layer. MLX quantizes its KV cache at runtime, so these
    must be dropped or ``load_weights(strict=True)`` rejects the checkpoint.
    """
    weights = _nvfp4_weights() | {
        f"self_attn.{projection}_proj.{projection}_scale": mx.array(
            scale, dtype=mx.float32
        )
        for projection, scale in [("k", 0.125), ("v", 0.25)]
    }

    transformed, quantization = _transform_modelopt_nvfp4_weights(
        weights, {"quant_method": "modelopt_mixed", "quant_algo": "MIXED_PRECISION"}
    )

    assert not any(
        key.endswith(".k_scale") or key.endswith(".v_scale") for key in transformed
    )
    assert transformed["layer.weight"].dtype == mx.uint32
    assert quantization == {"group_size": 16, "bits": 4, "mode": "nvfp4"}


def _hadamard_rotation(width, block):
    h = np.ones((1, 1), dtype=np.float32)
    while len(h) < block:
        h = np.block([[h, h], [h, -h]])
    return np.kron(np.eye(width // block, dtype=np.float32), h / np.sqrt(block))


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
@pytest.mark.parametrize("block", [512, 1024])
def test_signed_hadamard_matches_dense_reference(dtype, block):
    rng = np.random.default_rng(7)
    width = 2 * block
    x = mx.array(rng.normal(size=(2, 3, width)), dtype=dtype)
    signs = mx.array(rng.choice([-1.0, 1.0], size=width), dtype=mx.float32)
    rotation = _hadamard_rotation(width, block)
    expected = (np.asarray(x).astype(np.float32) * np.asarray(signs)) @ rotation
    actual = prism_ops.hadamard_transform(x, block, signs)
    restored = prism_ops.hadamard_transform(actual, block, signs, inverse=True)
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=1e-3)
    np.testing.assert_allclose(restored, x, atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("block", [0, 512])
def test_packed_projections_and_embedding_match_unrotated_dense_weights(block):
    mx.random.seed(3)
    width, rows = 1024, 8
    layer = prism_ops.HadamardQuantizedLinear(width, rows, block)
    layer.weight, layer.scales, layer.biases = mx.quantize(
        mx.random.normal((rows, width)), group_size=128, bits=2
    )
    if block:
        layer.signs = mx.where(mx.arange(width) % 3 == 0, -1.0, 1.0)
    dense = np.asarray(
        mx.dequantize(layer.weight, layer.scales, layer.biases, group_size=128, bits=2)
    )
    rotation = _hadamard_rotation(width, block) if block else np.eye(width)
    signs = np.asarray(layer.signs) if block else np.ones(width)
    unrotated = (dense @ rotation) * signs
    x = mx.random.normal((2, 3, width))
    np.testing.assert_allclose(
        layer(x), np.asarray(x) @ unrotated.T, atol=1e-4, rtol=1e-4
    )

    embedding = prism_ops.HadamardQuantizedEmbedding(width, rows, block)
    embedding.load_weights(tree_flatten(layer.parameters()))
    indices = mx.array([[0, 5], [2, 0]])
    expected = (dense.astype(np.float16).astype(np.float32) @ rotation) * signs
    actual = embedding(indices)
    assert actual.dtype == mx.float16
    np.testing.assert_allclose(
        actual, expected[np.asarray(indices)], atol=2e-3, rtol=1e-3
    )
    np.testing.assert_allclose(embedding.as_linear(x), layer(x), atol=1e-5)


@pytest.fixture
def packed_prism_checkpoint(tmp_path):
    text = qwen35.TextConfig(
        model_type="qwen3_5_text",
        hidden_size=512,
        intermediate_size=1024,
        linear_num_value_heads=4,
        linear_num_key_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
        rms_norm_eps=1e-6,
        vocab_size=64,
        max_position_embeddings=1024,
        full_attention_interval=2,
        rope_parameters={
            "type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [4, 6, 6],
        },
    )
    vision = qwen35.VisionConfig(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=512,
        num_heads=4,
        patch_size=16,
        num_position_embeddings=16,
    )
    source = qwen35.Model(
        qwen35.ModelConfig(
            text_config=text,
            vision_config=vision,
            model_type="qwen3_5",
            image_token_id=60,
            video_token_id=61,
            vision_start_token_id=62,
            vision_end_token_id=63,
        )
    )
    weights = dict(tree_flatten(source.parameters()))
    records = []
    for path, module in source.language_model.named_modules():
        if not isinstance(module, (nn.Linear, nn.Embedding)):
            continue
        if path.endswith(("in_proj_a", "in_proj_b")):
            continue
        key = "language_model." + path
        raw = weights.pop(key + ".weight")
        arrays = mx.quantize(raw, group_size=128, bits=2)
        for suffix, value in zip(("weight", "scales", "biases"), arrays):
            weights[key + "." + suffix] = value
        weights[key + ".signs"] = mx.where(mx.arange(raw.shape[1]) % 3 == 0, -1.0, 1.0)
        records.append(
            {
                "path": path,
                "block": 512,
                "embedding": isinstance(module, nn.Embedding),
                "dtype": "float16",
            }
        )
    config = asdict(source.config)
    config.update(
        model_type="prism_hadamard_qwen35",
        schema_version=2,
        modules=records,
        tensor_namespace="mlx-vlm-qwen3_5",
        base_model_type="qwen3_5",
        gdn_activation_layout="grouped",
        quantization={"bits": 2, "group_size": 128, "mode": "affine"},
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    return tmp_path, config, weights


def test_standard_loader_preserves_packed_weights_and_cached_decode(
    packed_prism_checkpoint,
):
    path, config, weights = packed_prism_checkpoint
    module, model_type = get_model_and_args(config)
    assert module is prism
    assert model_type == "prism_hadamard_qwen35"
    model = load_model(path)
    lm = model.language_model
    assert isinstance(lm.model.embed_tokens, prism_ops.HadamardQuantizedEmbedding)
    assert isinstance(lm.lm_head, prism_ops.HadamardQuantizedLinear)
    assert isinstance(model.vision_tower.blocks[0].attn.qkv, nn.Linear)
    assert isinstance(lm.layers[0].linear_attn.in_proj_a, nn.Linear)
    for key, value in tree_flatten(model.parameters()):
        assert mx.array_equal(value, weights[key]).item(), key

    tokens = mx.array([[1, 2, 3, 4]])
    full = lm(tokens).logits
    cache = lm.make_cache()
    prefill = lm(tokens[:, :3], cache=cache).logits
    decode = lm(tokens[:, 3:], cache=cache).logits
    mx.eval(full, prefill, decode)
    assert full.shape == (1, 4, 64)
    assert mx.all(mx.isfinite(full)).item()
    np.testing.assert_allclose(prefill, full[:, :3], atol=3e-3, rtol=3e-3)
    np.testing.assert_allclose(decode, full[:, 3:], atol=3e-3, rtol=3e-3)

    # The same entry point merges image features and supplies multimodal RoPE.
    image_tokens = mx.array([[1, 62, 60, 63, 2]])
    features = model.get_input_embeddings(
        image_tokens,
        mx.zeros((4, 3 * 2 * 16 * 16)),
        image_grid_thw=mx.array([[1, 2, 2]]),
    )
    result = lm(
        image_tokens,
        inputs_embeds=features.inputs_embeds,
        position_ids=features.position_ids,
    ).logits
    assert result.shape == (1, 5, 64)
    assert mx.all(mx.isfinite(result)).item()


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 1),
        ("tensor_namespace", "gguf"),
        ("gdn_activation_layout", "ungrouped"),
        ("modules", []),
        ("quantization", {"bits": 4, "group_size": 128, "mode": "affine"}),
    ],
)
def test_rejects_incompatible_pack_config(packed_prism_checkpoint, field, value):
    _, config, _ = packed_prism_checkpoint
    config[field] = value
    with pytest.raises(ValueError):
        prism.ModelConfig.from_dict(config)


@pytest.mark.parametrize("mutation", ["duplicate", "kind", "dtype", "block", "path"])
def test_rejects_invalid_module_manifest(packed_prism_checkpoint, mutation):
    _, config, _ = packed_prism_checkpoint
    config = copy.deepcopy(config)
    if mutation == "duplicate":
        config["modules"].append(config["modules"][0])
    else:
        field, value = {
            "kind": ("embedding", not config["modules"][0]["embedding"]),
            "dtype": ("dtype", "bfloat16"),
            "block": ("block", 2048),
            "path": ("path", "missing"),
        }[mutation]
        config["modules"][0][field] = value
    with pytest.raises(ValueError):
        prism.Model(prism.ModelConfig.from_dict(config))


@pytest.mark.parametrize("missing", [True, False])
def test_rejects_missing_or_invalid_signs(packed_prism_checkpoint, missing):
    _, config, weights = packed_prism_checkpoint
    key = "language_model.model.embed_tokens.signs"
    if missing:
        del weights[key]
    else:
        weights[key] = mx.zeros_like(weights[key])
    with pytest.raises(ValueError, match="sign"):
        prism.Model(prism.ModelConfig.from_dict(config)).sanitize(weights)


@pytest.mark.parametrize("batch,tokens", [(1, 101), (3, 17)])
def test_rfdetr_backbone_attention_matches_softmax_reference(batch, tokens):
    attention = DINOv2Attention(DINOv2Config(hidden_size=48, num_attention_heads=3))
    x = mx.random.normal((batch, tokens, 48), key=mx.random.key(0))

    def heads(t):
        return t.reshape(batch, tokens, 3, 16).transpose(0, 2, 1, 3)

    q, k, v = (
        heads(proj(x))
        for proj in (attention.q_proj, attention.k_proj, attention.v_proj)
    )
    scores = mx.softmax((q @ k.transpose(0, 1, 3, 2)) * attention.scale, axis=-1)
    expected = (scores @ v).transpose(0, 2, 1, 3).reshape(batch, tokens, 48)
    _assert_allclose(attention(x), attention.o_proj(expected))


def test_lfm3_partial_rope_preserves_pairs_in_both_halves():
    module = importlib.import_module("mlx_vlm.models.lfm3.language")
    rope = module.RotaryEmbedding(
        8, {"rope_theta": 10000, "partial_rotary_factor": 0.5}
    )
    x = mx.arange(16, dtype=mx.float32).reshape(1, 1, 2, 8) + 1
    y = np.asarray(rope(x, offset=9))
    np.testing.assert_array_equal(
        y[..., [2, 3, 6, 7]], np.asarray(x)[..., [2, 3, 6, 7]]
    )
    angles = np.arange(9, 11)[:, None] * np.array([1, 10000 ** (-2 / 8)])
    a, b = np.asarray(x)[..., :2], np.asarray(x)[..., 4:6]
    np.testing.assert_allclose(
        y[..., :2], a * np.cos(angles) - b * np.sin(angles), atol=2e-6
    )
    np.testing.assert_allclose(
        y[..., 4:6], b * np.cos(angles) + a * np.sin(angles), atol=2e-6
    )


def test_ernie55_situ_and_multimax_reference():
    from mlx_vlm.models.ernie5_5_moe.language import MultiMax, SiTU
    from mlx_vlm.tests.test_models import make_ernie55_model

    config = make_ernie55_model().config
    up = np.linspace(-100, 100, 97).astype(np.float32)
    gate = np.linspace(-30, 30, 97).astype(np.float32)
    expected = 4 * np.tanh(gate / 4) / (1 + np.exp(-gate)) * 25 * np.tanh(up / 25)
    np.testing.assert_allclose(
        SiTU(config)(mx.array(up), mx.array(gate)), expected, atol=2e-5, rtol=2e-5
    )
    head = MultiMax()
    head.multimax_ranges = mx.array([-2.0, 2.0, -3.0, 3.0])
    head.multimax_ts = mx.array([0.2, 0.3, 0.1, -0.1])
    expected = (
        gate
        + 0.2 * np.maximum(-2 - gate, 0)
        + 0.3 * np.maximum(gate - 2, 0)
        + 0.1 * np.maximum(-3 - gate, 0) ** 2
        - 0.1 * np.maximum(gate - 3, 0) ** 2
    )
    np.testing.assert_allclose(head(mx.array(gate)), expected, atol=2e-5, rtol=2e-5)


def test_ernie55_multi_router_selection_uses_bias_but_weights_do_not():
    from mlx_vlm.models.ernie5_5_moe.language import MultiRouter
    from mlx_vlm.tests.test_models import make_ernie55_model

    config = make_ernie55_model().config
    gate = MultiRouter(config)
    gate.weight = mx.random.normal(gate.weight.shape) * 0.2
    gate.weight_1 = mx.random.normal(gate.weight_1.shape) * 0.2
    gate.routed_scaling_factor_param = mx.array([0.5, 1.5, 2.0, 3.0])
    x = mx.random.normal((2, 3, config.hidden_size))
    bias = mx.array([0.1, 10.0, -10.0, 0.0])
    ids, actual = gate(x, bias)
    sigmoid = lambda y: 1 / (1 + np.exp(-y))
    scores = sigmoid(np.array(x) @ np.array(gate.weight).T) + sigmoid(
        np.array(x) @ np.array(gate.weight_1).T
    )
    expected_ids = np.argsort(-(scores + np.array(bias)), axis=-1)[..., :2]
    assert np.array_equal(np.sort(ids, axis=-1), np.sort(expected_ids, axis=-1))
    expected = np.take_along_axis(scores, np.array(ids), axis=-1)
    expected = (
        expected
        / expected.sum(-1, keepdims=True)
        * np.array(gate.routed_scaling_factor_param)[np.array(ids)]
    )
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


def test_ernie55_hyper_connection_epsilon_and_sinkhorn_reference():
    from mlx_vlm.tests.test_models import make_ernie55_model

    hc = make_ernie55_model(learned=True).layers[0].attn_hc
    hc.norm_eps = 0.5  # Distinguishes sqrt(mean)+eps from sqrt(mean+eps).
    x = mx.random.normal((2, 3, 4, 64))
    actual, post, comb = hc(x)
    residual = np.array(x)
    flat = residual.reshape(2, 3, -1)
    mixes = (
        flat @ np.array(hc.fn).T / (np.sqrt((flat**2).mean(-1, keepdims=True)) + 0.5)
    )
    pre = (
        1
        / (
            1
            + np.exp(-(mixes[..., :4] * np.array(hc.scale)[0] + np.array(hc.base)[:4]))
        )
        + hc.eps
    )
    expected_post = 2 / (
        1 + np.exp(-(mixes[..., 4:8] * np.array(hc.scale)[1] + np.array(hc.base)[4:8]))
    )
    expected_comb = (
        mixes[..., 8:] * np.array(hc.scale)[2] + np.array(hc.base)[8:]
    ).reshape(2, 3, 4, 4)
    expected_comb = np.exp(expected_comb - expected_comb.max(-1, keepdims=True))
    expected_comb = expected_comb / expected_comb.sum(-1, keepdims=True) + hc.eps
    expected_comb /= expected_comb.sum(-2, keepdims=True) + hc.eps
    for _ in range(hc.iters - 1):
        expected_comb /= expected_comb.sum(-1, keepdims=True) + hc.eps
        expected_comb /= expected_comb.sum(-2, keepdims=True) + hc.eps
    np.testing.assert_allclose(
        actual, (pre[..., None] * residual).sum(-2), atol=2e-6, rtol=2e-6
    )
    np.testing.assert_allclose(post, expected_post, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(comb, expected_comb, atol=2e-6, rtol=2e-6)


def _reference_sparse_attention(q, k, v, indices, scale):
    batch, q_heads, query_length, _ = q.shape
    kv_heads = k.shape[1]
    gqa = q_heads // kv_heads
    v_dim = v.shape[-1]
    outputs = []
    for b in range(batch):
        head_outs = []
        for h in range(q_heads):
            kv_h = h // gqa
            row_outs = []
            for qi in range(query_length):
                idx = indices[b, qi]
                valid = idx >= 0
                safe_idx = mx.maximum(idx, 0)
                kh = k[b, kv_h, safe_idx].astype(mx.float32)
                vh = v[b, kv_h, safe_idx].astype(mx.float32)
                scores = (q[b, h, qi : qi + 1].astype(mx.float32) @ kh.T) * scale
                scores = mx.where(
                    valid[None, :], scores, mx.array(-1e30, dtype=mx.float32)
                )
                weights = mx.softmax(scores, axis=-1)
                row_outs.append((weights @ vh).astype(q.dtype))
            head_outs.append(mx.concatenate(row_outs, axis=0))
        outputs.append(mx.stack(head_outs, axis=0))
    return mx.stack(outputs, axis=0).reshape(batch, q_heads, query_length, v_dim)


@pytest.mark.skipif(
    not (mx.default_device() == mx.gpu and mx.metal.is_available()),
    reason="Metal GPU required",
)
def test_indexed_sparse_attention_matches_reference():
    from mlx_vlm.models.sparse_attention import indexed_sparse_attention

    mx.random.seed(0)
    q = mx.random.normal((2, 8, 3, 64)).astype(mx.bfloat16)
    k = mx.random.normal((2, 4, 64, 64)).astype(mx.bfloat16)
    v = mx.random.normal((2, 4, 64, 64)).astype(mx.bfloat16)
    idx = mx.array(
        [
            [[0, 5, 17, 63, -1, -1, 12, 31]] * 3,
            [[1, 9, 24, 48, 62, -1, 3, 19]] * 3,
        ],
        dtype=mx.int32,
    )
    scale = 64**-0.5

    out = indexed_sparse_attention(q, k, v, idx, scale=scale)
    ref = _reference_sparse_attention(q, k, v, idx, scale=scale)
    mx.eval(out, ref)

    assert out is not None
    assert mx.all(mx.isfinite(out)).item()
    assert mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item() < 2e-2


@pytest.mark.skipif(
    not (mx.default_device() == mx.gpu and mx.metal.is_available()),
    reason="Metal GPU required",
)
def test_indexed_sparse_attention_offsets_past_int32_max():
    from mlx_vlm.models.sparse_attention import indexed_sparse_attention

    # Regression test for #2775: 64 * 133120 * 256 = 2,181,038,080 > 2^31 - 1.
    # Reuse one KV buffer (~4.36 GB in bf16) to keep peak memory moderate.
    info = mx.metal.device_info()
    if info.get("max_recommended_working_set_size", 0) < 10 * 1024**3:
        pytest.skip("Requires >=10 GiB Metal working set")

    batch, heads, key_len, dim, topk = 1, 64, 133120, 256, 16
    mx.random.seed(0)
    q = mx.random.normal((batch, heads, 1, dim)).astype(mx.bfloat16)
    kv = mx.random.normal((batch, heads, key_len, dim)).astype(mx.bfloat16)
    idx = mx.array([[[key_len - 1 - i for i in range(topk)]]], dtype=mx.int32)
    scale = dim**-0.5

    out = indexed_sparse_attention(q, kv, kv, idx, scale=scale)
    mx.eval(out)

    assert out is not None
    assert mx.all(mx.isfinite(out)).item()

    for h in (0, heads - 2, heads - 1):
        kh = kv[0, h, idx[0, 0]].astype(mx.float32)
        scores = (q[0, h, 0:1].astype(mx.float32) @ kh.T) * scale
        ref = (mx.softmax(scores, axis=-1) @ kh).astype(mx.bfloat16)
        diff = mx.max(
            mx.abs(out[0, h, 0].astype(mx.float32) - ref[0].astype(mx.float32))
        ).item()
        assert diff < 2e-2, f"head {h} max_abs_diff={diff}"


NUMPY_MASKED_SCATTER_MODULES = [
    "mlx_vlm.models.clef.clef",
    "mlx_vlm.models.cohere_compass.cohere_compass",
    "mlx_vlm.models.gemma3.gemma3",
    "mlx_vlm.models.idefics2.idefics2",
    "mlx_vlm.models.idefics3.idefics3",
    "mlx_vlm.models.lfm2_vl.lfm2_vl",
    "mlx_vlm.models.minimax_m3_vl.minimax_m3_vl",
    "mlx_vlm.models.nemotron_h_nano_omni.nemotron_h_nano_omni",
    "mlx_vlm.models.qwen3_5.qwen3_5",
    "mlx_vlm.models.qwen3_omni_moe.thinker",
    "mlx_vlm.models.qwen3_vl.qwen3_vl",
    "mlx_vlm.models.qwen3_vl_moe.qwen3_vl_moe",
    "mlx_vlm.models.step3p7.step3p7",
]


MLX_MASKED_SCATTER_MODULES = [
    "mlx_vlm.models.diffusion_gemma.language",
    "mlx_vlm.models.gemma3n.gemma3n",
    "mlx_vlm.models.gemma4.gemma4",
    "mlx_vlm.models.gemma4_unified.gemma4_unified",
    "mlx_vlm.models.inkling.inkling",
    "mlx_vlm.models.inkling2.inkling2",
    "mlx_vlm.models.mage_vl.mage_vl",
    "mlx_vlm.models.muse_glimmer.muse_glimmer",
]


def test_models_share_masked_scatter():
    from mlx_vlm.models.base import masked_scatter, masked_scatter_mlx

    for module_name in NUMPY_MASKED_SCATTER_MODULES:
        module = importlib.import_module(module_name)
        assert module.masked_scatter is masked_scatter, module_name

    for module_name in MLX_MASKED_SCATTER_MODULES:
        module = importlib.import_module(module_name)
        assert module.masked_scatter_mlx is masked_scatter_mlx, module_name


@pytest.mark.parametrize(
    "shape, image_runs",
    [
        ((1, 8, 5), [(0, 2), (5, 8)]),
        ((2, 7, 3), [(1, 4)]),
        ((1, 1, 4), []),
        ((2, 5, 6), [(0, 5)]),
        ((1, 4, 1), [(1, 3)]),
    ],
)
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_shared_masked_scatter_matches_flat_scatter(shape, image_runs, dtype):
    from mlx_vlm.models.base import masked_scatter

    rng = np.random.default_rng(0)
    embeds = rng.normal(size=shape).astype(np.float32)
    token_mask = np.zeros(shape[:2], dtype=bool)
    for start, end in image_runs:
        token_mask[:, start:end] = True
    mask = np.broadcast_to(token_mask[..., None], shape)
    features = rng.normal(size=(int(token_mask.sum()), shape[-1])).astype(np.float32)

    # Reference: the old flat scatter this implementation replaces.
    expected = embeds.reshape(-1).copy()
    expected[mask.reshape(-1)] = features.reshape(-1)
    expected = expected.reshape(shape)

    merged = masked_scatter(
        mx.array(embeds, dtype=dtype),
        mx.array(mask),
        mx.array(features, dtype=dtype),
    )

    assert merged.shape == shape
    assert merged.dtype == dtype
    np.testing.assert_array_equal(
        np.array(merged.astype(mx.float32)),
        np.array(mx.array(expected, dtype=dtype).astype(mx.float32)),
    )


@pytest.mark.parametrize("indexing", ["numpy", "mlx", "mlx-truncated", "mlx-cycle"])
def test_shared_masked_scatter_accepts_more_than_int32_elements(indexing):
    from mlx_vlm.models.base import masked_scatter, masked_scatter_mlx

    # One past floor((2**31 - 1) / 2560) tokens: the 1-D view of this
    # embedding no longer fits MLX's int32 shape dimensions.
    length, hidden = 838_861, 2_560
    assert length * hidden > np.iinfo(np.int32).max

    embeds = mx.zeros((1, length, hidden), dtype=mx.bfloat16)
    token_mask = (mx.arange(length) >= length - 4)[None, :, None]
    mask = mx.broadcast_to(token_mask, embeds.shape)
    features = mx.ones((4, hidden), dtype=mx.bfloat16)

    if indexing == "numpy":
        merged = masked_scatter(embeds, mask, features)
    else:
        merged = masked_scatter_mlx(
            embeds,
            token_mask[..., 0],
            features,
            allow_truncation=indexing == "mlx-truncated",
            cycle_features=indexing == "mlx-cycle",
        )

    assert merged.shape == embeds.shape
    assert merged.dtype == embeds.dtype


@pytest.mark.parametrize("n_features", [0, 1, 3])
def test_gemma3_masked_scatter_rejects_mismatched_feature_counts(n_features):
    from mlx_vlm.models.gemma3 import Model

    with pytest.raises(ValueError, match=f"tokens=2, features={n_features}"):
        Model.prepare_inputs_for_multimodal(
            4,
            0,
            7,
            mx.ones((1, n_features, 4)),
            mx.zeros((1, 3, 4)),
            mx.array([[7, 2, 7]]),
            mx.ones((1, 3)),
        )


@pytest.mark.parametrize("allow_truncation", [False, True])
def test_mlx_masked_scatter_compiled_matches_batched_reference(allow_truncation):
    from mlx_vlm.models.base import masked_scatter_mlx

    @mx.compile
    def merge(embeds, mask, features):
        return masked_scatter_mlx(
            embeds, mask, features, allow_truncation=allow_truncation
        )

    embeds = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    features = -np.arange(1, 13, dtype=np.float32).reshape(3, 4)
    for bits in ([0, 1, 0, 1, 0, 1], [1, 1, 0, 0, 1, 0]):
        mask = np.array(bits, dtype=bool).reshape(2, 3)
        expected = embeds.copy()
        expected[mask] = features
        actual = merge(mx.array(embeds), mx.array(mask), mx.array(features))
        np.testing.assert_array_equal(np.array(actual), expected)


def test_lfm2_vl_masked_scatter_counts_rows_above_int32_element_limit():
    from mlx_vlm.models.lfm2_vl import Model

    # Use broadcast views. Only the token mask needs to be evaluated here.
    length, width = 524_288, 4096
    features = mx.zeros((length, width), dtype=mx.bfloat16)
    embeds = features[None]
    ids = mx.ones((1, length), dtype=mx.int32)
    merged = Model.merge_input_ids_with_image_features(features, embeds, ids, 1)
    assert merged.shape == embeds.shape


def test_mlx_masked_scatter_grad_after_truncation():
    from mlx_vlm.models.base import masked_scatter_mlx

    def loss(embeds, features):
        return masked_scatter_mlx(
            embeds, mx.array([[False, True, False]]), features, allow_truncation=True
        ).sum()

    grad_embeds, grad_features = mx.grad(loss, argnums=(0, 1))(
        mx.zeros((1, 3, 2)), mx.ones((4, 2))
    )
    assert grad_embeds.tolist() == [[[1, 1], [0, 0], [1, 1]]]
    assert grad_features.tolist() == [[1, 1], [0, 0], [0, 0], [0, 0]]


def test_gemma4_masked_scatter_compiled_grad():
    from mlx_vlm.models import gemma4
    from mlx_vlm.tests.test_models import build_config, model_case

    config = build_config(gemma4, model_case("gemma4")["config"])
    config.image_token_id = 51
    model = gemma4.Model(config)

    def loss(ids, features):
        output = model.get_input_embeddings(
            ids, pixel_values=mx.zeros((1, 3, 48, 48)), cached_image_features=features
        )
        return output.inputs_embeds.sum()

    grad = mx.compile(mx.grad(loss, argnums=1))
    features = mx.ones((1, 2, config.text_config.hidden_size))
    # Reuse the compiled graph with different masks. Repeated rows accumulate
    # gradients and unused rows receive none.
    for ids, counts in [([51, 1, 51, 51], [2, 1]), ([1, 51, 2, 3], [1, 0])]:
        actual = grad(mx.array([ids]), features)
        assert mx.all(actual == mx.array(counts)[None, :, None]).item()


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_gemma4_masked_scatter_matches_flat_cycle(dtype):
    from mlx_vlm.models.base import masked_scatter_mlx

    def reference(embeds, mask, source):
        flat_mask = mask.reshape(-1).astype(np.int32)
        indices = np.cumsum(flat_mask) - 1
        aligned = source.reshape(-1)[indices % source.size]
        return np.where(flat_mask.astype(bool), aligned, embeds.reshape(-1)).reshape(
            embeds.shape
        )

    rng = np.random.default_rng(0)
    cases = [
        ((1, 8, 5), [(0, 2), (5, 8)], 0),  # token count == feature rows
        ((2, 7, 3), [(1, 4)], 2),  # fewer tokens than feature rows
        ((1, 6, 4), [(0, 2), (3, 6)], -1),  # more tokens than rows: rows cycle
        ((2, 5, 6), [(0, 5)], 0),  # every token is special
        ((2, 5, 6), [(1, 4)], -4),  # cycle across the batch boundary
        ((1, 4, 2), [], 2),  # no placeholders
    ]
    for shape, runs, delta in cases:
        embeds = rng.normal(size=shape).astype(np.float32)
        token_mask = np.zeros(shape[:2], dtype=bool)
        for start, end in runs:
            token_mask[:, start:end] = True
        mask = np.broadcast_to(token_mask[..., None], shape)
        features = rng.normal(size=(int(token_mask.sum()) + delta, shape[-1])).astype(
            np.float32
        )
        expected = reference(embeds, mask, features)

        merged = masked_scatter_mlx(
            mx.array(embeds, dtype=dtype),
            mx.array(token_mask),
            mx.array(features, dtype=dtype),
            cycle_features=True,
        )

        assert merged.shape == shape
        assert merged.dtype == dtype
        np.testing.assert_array_equal(
            np.array(merged.astype(mx.float32)),
            np.array(mx.array(expected, dtype=dtype).astype(mx.float32)),
        )
