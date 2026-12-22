"""Numerical and cache contracts for the native Mistral 5 kernels."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_vlm.models.mistral5 import Model, ModelConfig
from mlx_vlm.models.mistral5.config import TextConfig, from_consolidated
from mlx_vlm.models.mistral5.gdp import causal_silu, grouped_update, unit
from mlx_vlm.models.mistral5.language import PackedExperts, RMSNorm
from mlx_vlm.models.mistral5.output import OutputProjection
from mlx_vlm.models.mistral5.weights import partition_experts


@pytest.mark.parametrize("topk", [3, 64])
@pytest.mark.parametrize("length", [7, 11])
def test_mistral5_padding_mask(mistral5_params, topk, length):
    mx.random.seed(11)
    config = ModelConfig.from_dict(from_consolidated(mistral5_params))
    config.text_config.dsa["topk"] = topk
    model = Model(config)
    model.eval()
    x = mx.arange(1, length + 1)[None]
    pad = mx.full((1, 2), 11)
    batch = mx.concatenate(
        [
            mx.concatenate([pad, x[:, :-2]], axis=1),
            x,
            mx.concatenate([x[:, :-2], pad], axis=1),
        ]
    )
    positions = mx.arange(length)
    mask = mx.stack([positions >= 2, positions >= 0, positions < length - 2]).astype(
        mx.int32
    )
    expected = model(x).logits
    for forward, kwargs in [
        (model, dict(mask=mask)),
        (model, dict(attention_mask=mask)),
        (model.language_model, dict(mask=mask)),
    ]:
        logits = forward(batch, **kwargs).logits
        assert mx.allclose(logits[0, 2:], expected[0, :-2], atol=2e-5).item()
        assert mx.allclose(logits[1], expected[0], atol=2e-5).item()
        assert mx.allclose(logits[2, :-2], expected[0, :-2], atol=2e-5).item()

    # Padding in a prefill chunk must remain invisible to later decode steps.
    cache = model.language_model.make_cache()
    model(batch, mask=mask, cache=cache)
    logits = model(mx.full((3, 1), length - 1), cache=cache).logits
    for row in (0, 2):
        assert mx.allclose(logits[row, 0], expected[0, -2], atol=2e-5).item()


def test_mistral5_round_after_silu_and_rms_scale():
    mx.random.seed(310)
    x = mx.random.normal((2, 11, 64)).astype(mx.bfloat16)
    w = mx.random.normal((64, 4, 1)).astype(mx.bfloat16)
    raw = sum(x[:, i : i + 8].astype(mx.float32) * w[:, i, 0] for i in range(4))
    reference = (raw / (1 + mx.exp(-raw))).astype(x.dtype)
    assert mx.array_equal(causal_silu(x, w), reference).item()
    norm = RMSNorm(64, eps=1e-5)
    norm.weight = w[:, 0, 0]
    v = x.astype(mx.float32)
    expected = v * mx.rsqrt((v * v).mean(-1, keepdims=True) + norm.eps)
    expected = (expected * norm.weight.astype(mx.float32)).astype(x.dtype)
    assert mx.array_equal(norm(x), expected).item()


@pytest.mark.parametrize("steps, heads", [(63, 2), (64, 24), (129, 2)])
def test_mistral5_grouped_prefill(steps, heads):
    # The second tile begins inside a token's three updates.
    mx.random.seed(steps)
    shape = (2, steps, heads)
    q = unit(mx.random.normal((*shape, 32)))
    k = unit(mx.random.normal((*shape, 32)))
    v = mx.random.normal((*shape, 16))
    g = -mx.random.uniform(shape=shape) * (mx.arange(steps)[:, None] % 3 == 0)
    beta = mx.random.uniform(shape=shape)
    state = mx.random.normal((2, heads, 16, 32))
    mask = mx.stack([mx.arange(steps) >= 5, mx.arange(steps) < steps - 7])
    actual, final = grouped_update(q, k, v, g, beta, state, mask)
    q, k, v, g, beta, carry, mask = map(np.array, (q, k, v, g, beta, state, mask))
    rows = []
    for i in range(steps):
        old = carry
        key = k[:, i, :, None, :]
        carry = carry * np.exp(g[:, i, :, None, None])
        delta = (v[:, i] - (carry * key).sum(-1)) * beta[:, i, :, None]
        carry = carry + delta[..., None] * key
        carry = np.where(mask[:, i, None, None, None], carry, old)
        y = (carry * q[:, i, :, None, :]).sum(-1) / np.sqrt(32.0)
        rows.append(np.where(mask[:, i, None, None], y, 0))
    np.testing.assert_allclose(np.array(actual), np.stack(rows, 1), atol=2e-5)
    np.testing.assert_allclose(np.array(final), carry, atol=2e-5)


@pytest.mark.parametrize("n", [1, 37])
def test_mistral5_four_way_experts(mistral5_params, n):
    mx.random.seed(31)
    config = TextConfig.from_dict(from_consolidated(mistral5_params)["text_config"])
    config.moe.update(expert_hidden_dim=7168, expert_latent_dim=128)
    experts = PackedExperts(config)
    experts.eval()
    x = mx.random.normal((1, n, 128)).astype(mx.bfloat16)
    indices = mx.array([[[3, 0], [1, 2]] * n], mx.uint32)[:, :n]
    weights = mx.random.uniform(shape=indices.shape)
    down = mx.random.normal((4, 128, 7168)).astype(mx.bfloat16) * 0.01
    w, s = mx.quantize(down, bits=4, group_size=32, mode="mxfp4")
    packed = {"ffn.experts.fc2.weight": w, "ffn.experts.fc2.scales": s}
    partition_experts(packed, config.moe)
    partition_experts(packed, config.moe)  # Reloading a converted checkpoint.
    experts.fc2.weight = packed["ffn.experts.fc2.weight"]
    experts.fc2.scales = packed["ffn.experts.fc2.scales"]
    assert experts.fc2.weight.shape == (16, 128, 224)
    up = experts.activation(experts.fc1(x[..., None, None, :], indices))
    partial = []
    for inputs, weight, scale in zip(
        mx.split(up, 4, -1), mx.split(w, 4, -1), mx.split(s, 4, -1)
    ):
        z = mx.gather_qmm(
            inputs,
            weight,
            scale,
            rhs_indices=indices,
            group_size=32,
            bits=4,
            mode="mxfp4",
        ).squeeze(-2)
        partial.append((z * weights[..., None]).sum(-2).astype(mx.bfloat16))
    expected = mx.stack(partial).astype(mx.float32).sum(0).astype(x.dtype)
    actual = experts.weighted(x, indices, weights)
    assert actual.dtype == x.dtype
    assert mx.array_equal(actual, expected).item()


def test_mistral5_output_projection():
    mx.random.seed(17)
    head = OutputProjection(256, 512, bias=False)
    head.set_dtype(mx.bfloat16)
    head.eval()
    x = mx.random.normal((3, 4, 256)).astype(mx.bfloat16)
    logits = head(x)
    assert logits.dtype == mx.float32
    assert mx.allclose(logits, x.astype(mx.float32) @ head.weight.T, atol=1e-5).item()
    steps = mx.concatenate([head(x[:, i : i + 1]) for i in range(4)], axis=1)
    assert mx.array_equal(logits, steps).item()


@pytest.mark.parametrize("sizes", [[0, 7, 9, 2, 0, 1, 0], [17, 0, 30, 21, 0]])
def test_mistral5_sorted_experts(sizes):
    from mlx_vlm.models.mistral5.mxfp4 import ExpertLinear

    mx.random.seed(124)
    layer = ExpertLinear(
        1024, 64, len(sizes), bias=False, group_size=32, bits=4, mode="mxfp4"
    )
    layer.eval()
    ids = mx.array(np.repeat(np.arange(len(sizes)), sizes), mx.uint32)
    x = mx.random.normal((ids.size, 1, 1024)).astype(mx.bfloat16)
    expected = mx.gather_qmm(
        x,
        layer.weight,
        layer.scales,
        rhs_indices=ids,
        group_size=32,
        bits=4,
        mode="mxfp4",
        sorted_indices=True,
    )
    actual = layer(x, ids, sorted_indices=True)
    assert actual.dtype == mx.bfloat16
    assert mx.allclose(actual, expected, rtol=0.008, atol=1e-6).item()


@pytest.mark.parametrize("left", [False, True])
def test_mistral5_prefill_cache_after_padding(mistral5_params, left):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.mistral5.attention import GatedDeltaProduct

    mx.random.seed(123)
    config = TextConfig.from_dict(from_consolidated(mistral5_params)["text_config"])
    layer = GatedDeltaProduct(config)
    layer.eval()
    x = mx.random.normal((2, 45, config.hidden_size))
    cache = ArraysCache(2, left_padding=[0, 7] if left else None)
    if not left:
        cache.prepare(lengths=[45, 38])
    layer(x, cache)
    cache.finalize()
    next_x = mx.random.normal((2, 1, config.hidden_size))
    actual = layer(next_x, cache)
    for i, sequence in enumerate((x[:1], x[1:, 7:] if left else x[1:, :-7])):
        single = ArraysCache(2)
        for t in range(sequence.shape[1]):
            layer(sequence[:, t : t + 1], single)
        expected = layer(next_x[i : i + 1], single)
        assert mx.allclose(actual[i], expected[0], atol=2e-5).item()
        assert cache[1].dtype == mx.float32
        for state, ref in zip(cache.state, single.state):
            assert mx.allclose(state[i], ref[0], atol=2e-5).item()


def test_mistral5_single_tile_attention():
    from mlx_vlm.models.mistral5.attention import _single_tile_attention

    mx.random.seed(66)
    q = mx.random.normal((2, 9, 4, 256)).astype(mx.bfloat16)
    k = mx.random.normal((2, 1, 64, 256)).astype(mx.bfloat16)
    v = mx.random.normal(k.shape).astype(mx.bfloat16)
    mask = mx.arange(64) <= mx.arange(55, 64)[:, None]
    actual = _single_tile_attention(q, k, v, "causal")
    logits = (
        q.astype(mx.float32).swapaxes(1, 2) @ k.astype(mx.float32).swapaxes(2, 3) / 16
    )
    logits = mx.where(mask, logits, -mx.inf)
    weights = mx.exp(logits - logits.max(axis=-1, keepdims=True))
    result = weights.astype(q.dtype).astype(mx.float32) @ v.astype(mx.float32)
    expected = (result / weights.sum(axis=-1, keepdims=True)).astype(q.dtype)
    assert mx.allclose(actual, expected.swapaxes(1, 2), atol=0.004).item()
    padding = mx.stack([mask, mx.zeros_like(mask)])[:, None]
    padded = _single_tile_attention(q, k, v, padding)
    assert mx.array_equal(actual[0], padded[0]).item()
    assert mx.all(padded[1] == 0).item()
