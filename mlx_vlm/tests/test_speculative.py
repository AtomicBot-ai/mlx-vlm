"""Shared speculative generation, drafter, verification, and cache contracts."""

import importlib
import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from itertools import product
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

import mlx_vlm.speculative.utils as speculative
from mlx_vlm.generate.ar import BatchGenerator, _make_cache, generate_step
from mlx_vlm.models import fast_ops
from mlx_vlm.models import quantized_verifier as quantized
from mlx_vlm.models.base import InputEmbeddingsFeatures, LanguageModelOutput
from mlx_vlm.models.cache import ArraysCache, BatchKVCache, KVCache, RotatingKVCache
from mlx_vlm.models.linear import native_batch_linear
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
from mlx_vlm.quantization.nvfp4 import ScaledQuantizedLinear
from mlx_vlm.speculative import common, mtp
from mlx_vlm.speculative.cache_state import start_speculative_cache
from mlx_vlm.speculative.drafters import (
    load_drafter,
    resolve_drafter_kind,
    validate_drafter_compatibility,
)
from mlx_vlm.speculative.drafters.compatibility import validate_dflash_target
from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter
from mlx_vlm.speculative.ops import linear as verifier_linear
from mlx_vlm.speculative.utils import _mtp_verify_target, _speculative_walk_batch
from mlx_vlm.split_mtp import split_mtp
from mlx_vlm.tests.test_models import (
    TINY_DEFAULTS,
    TINY_MODELS,
    build_config,
    make_ernie55_model,
    model_case,
    tiny_config,
    tiny_language_model,
)
from mlx_vlm.utils import (
    StoppingCriteria,
    ThinkingBudgetCriteria,
    get_model_and_args,
    get_model_type,
)

parametrize = pytest.mark.parametrize
DATA = json.loads(Path(__file__).with_name("model_cases.json").read_text())[
    "speculative"
]


def inkling2_dspark_case(dtype=mx.float32, config=None):
    from mlx_vlm.models.inkling2 import Model, ModelConfig
    from mlx_vlm.speculative.drafters.inkling2_dspark import Model as Draft
    from mlx_vlm.speculative.drafters.inkling2_dspark import ModelConfig as DraftConfig

    if config is None:
        config = deepcopy(model_case("inkling2")["config"])
        config["mtp_config"] = deepcopy(DATA["inkling2_dspark"])
    target = Model(ModelConfig.from_dict(config))
    draft = Draft(
        DraftConfig(
            text_config={**config["text_config"], "mtp_config": config["mtp_config"]}
        )
    )
    target.set_dtype(dtype)
    draft.set_dtype(dtype)
    # Keep target routing away from ties when comparing chunk shapes.
    for layer in target.layers:
        layer.mlp.e_score_correction_bias = mx.arange(4, dtype=mx.float32)
    target.eval()
    draft.eval()
    return target, draft


@parametrize("location", ["root", "text", "loop"])
def test_inkling2_dspark_native_and_standalone_loading(tmp_path, location):
    config = deepcopy(model_case("inkling2")["config"])
    config.update(model_type="inkling2", mtp_config=deepcopy(DATA["inkling2_dspark"]))
    if location == "loop":
        config["model_type"] = "inkling2_loop"
        config["text_config"].update(
            model_type="inkling2_loop_text",
            n_layers_per_attn_res_block=1,
            loop_config={
                "core_start": 1,
                "core_end": 2,
                "num_passes": 3,
                "gate_rank": 8,
            },
        )
        config["mtp_config"]["target_layer_ids"] = [1, 3, 5]
    target, draft = inkling2_dspark_case(mx.bfloat16, config)
    if location == "text":
        config["text_config"]["mtp_config"] = config.pop("mtp_config")
    # Target quantization must not quantize the BF16 sidecar.
    config["quantization"] = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = dict(tree_flatten(draft.parameters()))
    mx.save_safetensors(str(tmp_path / "mtp.safetensors"), weights)
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), {"norm.weight": mx.zeros((32,))}
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"norm.weight": "model.safetensors"}})
    )
    loaded, kind = load_drafter(str(tmp_path))
    assert kind == resolve_drafter_kind(tmp_path) == "dflash"
    equal(dict(tree_flatten(loaded.parameters())), weights)
    validate_drafter_compatibility(target, loaded, kind)
    output = get_mtp_splitter(source_config=config).split(
        str(tmp_path), str(tmp_path / "draft")
    )
    standalone, kind = load_drafter(str(output))
    equal(dict(tree_flatten(standalone.parameters())), weights)
    assert kind == "dflash"
    del weights["markov_head.rnn_proj.bias"]
    mx.save_safetensors(str(tmp_path / "mtp.safetensors"), weights)
    with pytest.raises(ValueError, match="Missing|missing"):
        load_drafter(str(tmp_path))


def test_inkling2_dspark_capture_inputs_and_final_norm():
    target, _ = inkling2_dspark_case()
    lm = target.language_model
    ids = mx.array([[1, 2, 3, 4, 5]])
    x, blocks, expected = lm.model.embed(ids), [], []
    for layer in lm.layers:
        expected.append(x)
        x = layer(x, blocks)
    expected.append(
        lm.model.norm(lm.model.final_input(blocks, x)[..., 0, :]).astype(x.dtype)
    )
    equal(
        lm(ids, capture_layer_ids=[3, 0, 2]).hidden_states,
        [expected[i] for i in [3, 0, 2]],
    )
    for invalid in ([0, 0], [-1], [4], [True]):
        with pytest.raises(ValueError, match="capture_layer_ids"):
            lm(ids, capture_layer_ids=invalid)


@parametrize("dtype,tol", [(mx.float32, 3e-5), (mx.bfloat16, 0.04)])
@parametrize("retained", [[1, 3], [4, 2], [0, 0]])
def test_inkling2_dspark_ragged_rollback_and_abort(dtype, tol, retained):
    target, draft = inkling2_dspark_case(dtype)
    lm = target.language_model
    cache = _make_cache(lm, [0, 0])
    prefix = mx.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    mx.eval(lm(prefix, cache=cache).logits)
    controls = [[c.extract(row) for c in cache] for row in range(2)]
    block = mx.array([[11, 12, 13, 14], [15, 16, 17, 18]])
    out = lm(
        block,
        cache=cache,
        capture_layer_ids=draft.config.target_layer_ids,
        speculative_verify=True,
    )
    mx.eval(out.logits)
    if retained == [0, 0]:
        out.gdn_states.abort()
    else:
        out.gdn_states.commit(retained)
    for row, length in enumerate(retained):
        for i in range(length):
            mx.eval(lm(block[row : row + 1, i : i + 1], cache=controls[row]).logits)
        actual = [c.extract(row) for c in cache]
        equal(
            lm(mx.array([[19]]), cache=actual).logits,
            lm(mx.array([[19]]), cache=controls[row]).logits,
            atol=tol,
            rtol=tol,
        )
        for a, b in zip(actual, controls[row]):
            equal(a[1].state, b[1].state, atol=tol, rtol=tol)


@parametrize("width", [0, 3, 7])
@parametrize("length", [1, 8])
def test_inkling2_dspark_masked_convolution_history(width, length):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.inkling2.language import _update_conv_cache
    from mlx_vlm.models.inkling.language import _next_conv_state

    mx.random.seed(99)
    initial = mx.random.normal((4, width, 16))
    inputs = mx.random.normal((4, length, 16))
    positions = mx.arange(length)[None]
    mask = (positions >= mx.array([2, 0, 0, 0])[:, None]) & (
        positions < mx.array([length, 4, 0, length])[:, None]
    )
    for retained in ([0, 1, 4, 8], [8, 5, 3, 0]):
        retained = [min(n, length) for n in retained]
        cache = ArraysCache(1)
        cache[0] = initial
        cache.start_speculation(length)
        _update_conv_cache(cache, 0, initial, inputs, mask)
        cache.commit_speculation(retained)
        expected = mx.concatenate(
            [
                (
                    _next_conv_state(
                        initial[row : row + 1],
                        inputs[row : row + 1, :keep],
                        mask[row : row + 1, :keep],
                    )
                    if keep
                    else initial[row : row + 1]
                )
                for row, keep in enumerate(retained)
            ]
        )
        equal(cache[0], expected, atol=0, rtol=0)


@parametrize("batch", [1, 4])
@parametrize("length", [1, 2, 3, 8])
@parametrize("masked", [False, True])
def test_inkling2_short_convolution_native_fp32_rounding(
    batch, length, masked, monkeypatch
):
    from mlx_vlm.models.inkling2 import kernels
    from mlx_vlm.models.inkling2.language import ShortConvolution

    conv = ShortConvolution(128, 4, 0)
    conv.set_dtype(mx.bfloat16)
    conv.eval()
    actual, reference = ArraysCache(4), ArraysCache(4)
    state = mx.random.normal((batch, 3, 128))
    actual[0] = reference[0] = state
    x = mx.random.normal((batch, length, 128)).astype(mx.bfloat16)
    mask = None
    if masked:
        positions = mx.arange(length)[None]
        mask = (positions >= mx.array([0, 1, 0, length][:batch])[:, None]) & (
            positions < mx.array([length, length, length - 1, length][:batch])[:, None]
        )
    actual.start_speculation(length)
    reference.start_speculation(length)
    calls = []
    kernel = kernels._short_convolution

    def record(*args):
        calls.append(True)
        return kernel(*args)

    monkeypatch.setattr(kernels, "_short_convolution", record)
    output = conv(x, actual, mask)
    expected_calls = int(mx.metal.is_available() and mx.default_device() == mx.gpu)
    with monkeypatch.context() as patch:
        patch.setattr(mx.metal, "is_available", lambda: False)
        expected = conv(x, reference, mask)
    assert len(calls) == expected_calls
    retained = [length] if batch == 1 else [0, 1, length - 1, length]
    actual.commit_speculation(retained)
    reference.commit_speculation(retained)
    equal(output, expected, atol=0, rtol=0)
    equal(actual.state, reference.state, atol=0, rtol=0)
    assert actual[0].dtype == mx.float32


@parametrize("output_dtype", [mx.float32, mx.bfloat16])
def test_inkling2_sconv_fuses_residual_and_preserves_rollback(
    output_dtype, monkeypatch
):
    from mlx_vlm.models.inkling2.language import ShortConvolution

    conv = ShortConvolution(128, 4, 0)
    conv.set_dtype(mx.bfloat16)
    conv.eval()
    # The decoder can hand the convolution strided projections and FP32 residuals.
    key = mx.random.key(73)
    x = mx.random.normal((3, 4, 256), key=key).astype(mx.bfloat16)[..., ::2]
    state = mx.random.normal((3, 3, 256), key=key)[..., 1::2]
    residual = mx.random.normal((3, 8, 128), key=key)[:, ::2]
    actual, reference = ArraysCache(1), ArraysCache(1)
    for cache in (actual, reference):
        cache[0] = state
        cache.start_speculation(4)
    out = conv(x, actual, residual=residual, output_dtype=output_dtype)
    with monkeypatch.context() as patch:
        patch.setattr(mx.metal, "is_available", lambda: False)
        rounded = conv(x, reference)
    expected = (rounded.astype(mx.float32) + residual).astype(output_dtype)
    assert out.dtype == output_dtype
    assert mx.array_equal(out, expected).item()
    assert mx.array_equal(actual[0], reference[0]).item()
    for cache in (actual, reference):
        cache.commit_speculation([0, 2, 4])
    assert mx.array_equal(actual[0], reference[0]).item()


@parametrize("rank", [None, 0, 1])
def test_inkling2_fp32_head_cache_preserves_logits_and_reload(rank, monkeypatch):
    target, _ = inkling2_dspark_case(mx.bfloat16)
    lm = target.language_model
    lm.lm_head = nn.Linear(32, 16384, bias=False)
    lm.lm_head.set_dtype(mx.bfloat16)
    lm.config.unpadded_vocab_size = 16370
    if rank is not None:
        lm.sharding_group = NS(size=lambda: 2, rank=lambda: rank)
    h = mx.random.normal((4, 3, 32)).astype(mx.bfloat16)
    for _ in range(2):
        # Replacing checkpoint weights must invalidate the retained conversion.
        lm.lm_head.weight = mx.random.normal((16384, 32)).astype(mx.bfloat16)
        expected = h.astype(mx.float32) @ lm.lm_head.weight.astype(mx.float32).T

        def gather(local, group):
            parts = [
                part.reshape(1, -1, 8192) for part in mx.split(expected, 2, axis=-1)
            ]
            equal(local, parts[rank], atol=0, rtol=0)
            return mx.concatenate(parts)

        if rank is not None:
            monkeypatch.setattr(mx.distributed, "all_gather", gather)
        actual = lm._logits_from_norm(h)
        cap = lm.config.final_logit_softcapping
        if cap:
            expected = mx.tanh(expected / cap) * cap
        equal(actual, expected[..., : lm.config.unpadded_vocab_size], atol=0, rtol=0)
        assert actual.dtype == mx.float32
        assert lm.lm_head.weight.dtype == mx.bfloat16
        if mx.metal.is_available() and mx.default_device() == mx.gpu:
            assert lm._head_projection_cache[0] is lm.lm_head.weight
        assert not any(
            "_head_projection_cache" in name
            for name, _ in tree_flatten(lm.parameters())
        )


def test_inkling2_dspark_draft_context_window_and_budget():
    target, draft = inkling2_dspark_case()
    draft.bind(target)
    hidden = mx.random.normal((1, 7, 3 * 32))
    full, short = draft.make_cache(), draft.make_cache()
    all_tokens = draft.draft_block(1, hidden, full, 4, greedy)
    token = draft.draft_block(1, hidden, short, 2, greedy)
    equal(token, all_tokens[:, :1])
    assert all(c.offset == 7 for c in full)
    assert full[0].keys.shape[2] <= 4
    for a, b in zip(full, short):
        equal(a.state, b.state)
    # A second round keeps only committed target context, never mask positions.
    draft.draft_block(2, hidden[:, :2], full, 4, greedy)
    assert all(c.offset == 9 for c in full)
    assert draft.draft_block(1, hidden, [], 1, greedy).shape == (1, 0)


def test_inkling2_dspark_distributed_draft_cache_ownership(monkeypatch):
    mx.random.seed(96)
    target, draft = inkling2_dspark_case(mx.bfloat16)
    draft.bind(target)
    group = NS(size=lambda: 2, rank=lambda: current_rank)
    target.language_model.sharding_group = group
    contributions = []

    def all_sum(value, group):
        contributions.append(value)
        return value

    monkeypatch.setattr(mx.distributed, "all_sum", all_sum)
    references = [draft.make_cache() for _ in range(4)]
    caches = [[draft.make_cache() for _ in range(4)] for _ in range(2)]
    for lengths, keep, add in (
        ([9, 3, 8, 1], None, False),
        ([1, 3], [1, 3], False),  # Both survivors belong to rank one.
        ([2, 1, 4], None, True),  # Merge a fresh row without moving owners.
        ([3], [1], False),  # A resumed singleton must keep its previous owner.
    ):
        if keep is not None:
            references = [references[i] for i in keep]
            caches = [[row[i] for i in keep] for row in caches]
        if add:
            references.append(draft.make_cache())
            for row in caches:
                row.append(draft.make_cache())
        hidden = [mx.random.normal((1, n, 96)).astype(mx.bfloat16) for n in lengths]
        anchors = [3] * len(lengths)
        expected = mx.concatenate(
            [
                draft.draft_block(a, h, c, 4, greedy)
                for a, h, c in zip(anchors, hidden, references)
            ]
        )
        contributions.clear()
        for current_rank in range(2):
            draft.draft_batch_greedy(
                anchors, hidden, caches[current_rank], 4, greedy, mx.int32
            )
            for row, reference in zip(caches[current_rank], references):
                if row[0]._draft_rank == current_rank:
                    for actual, ref in zip(row, reference):
                        assert actual.offset == ref.offset
                        equal(actual.state, ref.state)
        assert len(contributions) == 2
        equal(contributions[0] + contributions[1], expected)
        caches = deepcopy(caches)

    # A fresh singleton keeps replicated execution and adds no collective.
    contributions.clear()
    singleton = draft.make_cache()
    actual = draft.draft_batch_greedy([3], hidden, [singleton], 4, greedy, mx.int32)
    expected = draft.draft_block(3, hidden[0], draft.make_cache(), 4, greedy)
    equal(actual, expected)
    assert not contributions and not hasattr(singleton[0], "_draft_rank")


@parametrize("batch", [2, 4])
def test_inkling2_dspark_local_batch_preserves_logits_and_ragged_cache(batch):
    target, draft = inkling2_dspark_case(mx.bfloat16)
    draft.bind(target)
    references = [draft.make_cache() for _ in range(batch)]
    caches = [draft.make_cache() for _ in range(batch)]
    for depth, lengths in ((3, [9, 3, 8, 1]), (2, [2, 1, 3, 2]), (4, [1, 4, 2, 1])):
        hidden = [
            mx.random.normal((1, n, 96)).astype(mx.bfloat16) for n in lengths[:batch]
        ]
        anchors = list(range(3, 3 + batch))
        ref_logits, actual_logits = [], []

        def reference_sampler(x):
            ref_logits.append(x)
            return mx.argmax(x, axis=-1)

        def actual_sampler(x):
            actual_logits.append(x)
            return mx.argmax(x, axis=-1)

        expected = mx.concatenate(
            [
                draft.draft_block(a, h, c, depth, reference_sampler)
                for a, h, c in zip(anchors, hidden, references)
            ]
        )
        actual = draft._draft_local_batch(
            anchors, hidden, caches, depth, actual_sampler, mx.int32
        )
        count = depth - 1
        expected_logits = mx.stack(
            [
                mx.concatenate(ref_logits[row * count : (row + 1) * count])
                for row in range(batch)
            ]
        )
        equal(mx.stack(actual_logits, axis=1), expected_logits, atol=0, rtol=0)
        equal(actual, expected)
        for row, reference in zip(caches, references):
            for a, b in zip(row, reference):
                assert a.offset == b.offset
                equal(a.state, b.state, atol=0, rtol=0)


@parametrize("dtype", [mx.float32, mx.bfloat16])
def test_inkling2_dspark_markov_head_reference(dtype):
    target, draft = inkling2_dspark_case(dtype)
    draft.bind(target)
    head = draft.markov_head

    # Independent FP64 fold, followed by the checkpoint's explicit rounding.
    def array(x):
        return np.array(x.astype(mx.float32)).astype(np.float64)

    folded = array(target.language_model.lm_head.weight) @ array(head.hidden_out.weight)
    equal(head._fold_weight, mx.array(folded.astype(np.float32)).astype(dtype))
    state = mx.zeros((1, draft.config.markov_rank), dtype)
    hidden, context = mx.random.normal((1, 1, 32)).astype(dtype), mx.random.normal(
        (1, 1, 32)
    ).astype(dtype)
    term = head.context(hidden, context)[:, 0]
    previous = mx.array([3])

    def rounded(x):
        return array(mx.array(np.asarray(x, dtype=np.float32)).astype(dtype))

    raw = rounded(
        np.concatenate([array(state), array(head.markov_w1(previous))], -1)
        @ array(head.rnn_proj.weight[:, :16]).T
        + array(term)
    )
    gate, candidate, output = np.split(raw, 3, axis=-1)
    gate, candidate = rounded(1 / (1 + np.exp(-gate))), rounded(np.tanh(candidate))
    expected = rounded(
        rounded(gate * array(state)) + rounded(rounded(1 - gate) * candidate)
    )
    actual, _ = head.step(state, previous, term)
    equal(
        actual,
        mx.array(expected.astype(np.float32)).astype(dtype),
        atol=1e-6,
        rtol=1e-6,
    )


@parametrize("temperature", [0, 0.7])
@parametrize("prefill_step_size", [None, 2])
@parametrize("dtype", [mx.float32, mx.bfloat16])
def test_inkling2_dspark_standard_generation_and_reset(
    temperature, prefill_step_size, dtype, monkeypatch
):
    mx.random.seed(73)
    target, draft = inkling2_dspark_case(dtype)
    calls = []
    forward = type(target.language_model).__call__

    def record(self, inputs=None, *args, **kwargs):
        embeddings = kwargs.get("inputs_embeds")
        calls.append(inputs.shape[1] if inputs is not None else embeddings.shape[1])
        return forward(self, inputs, *args, **kwargs)

    monkeypatch.setattr(type(target.language_model), "__call__", record)
    options = dict(temperature=temperature, prefill_step_size=prefill_step_size)
    expected = generated(target, **options)
    for _ in range(2):
        calls.clear()
        assert generated(target, draft, **options) == expected
        prefix = [2, 1, 1] if prefill_step_size else [4]
        assert calls[: len(prefix)] == prefix
        assert draft.draft_lens and sum(draft.draft_lens) > 0


def mistral_dspark_case():
    from mlx_vlm.models.mistral_large4.config import TextConfig
    from mlx_vlm.models.mistral_large4.language import LanguageModel
    from mlx_vlm.speculative.drafters.mistral_large4_dspark import Model, ModelConfig

    args = TextConfig(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=64,
        kv_lora_rank=8,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        index_topk=4,
        index_head_dim=8,
        index_n_heads=2,
        mtp_config={
            "n_layers": 2,
            "depth": 3,
            "target_activation_layers": "0,2,3",
            "ragged_attention": "4,4",
            "norm_strategy": "eagle",
            "dspark": {
                "markov_rank": 8,
                "head_type": "rnn",
                "draft_input": "position_specific",
            },
        },
    )
    target = LanguageModel(args)
    draft = Model(ModelConfig(text_config=args))
    target.eval()
    draft.eval()
    return target, draft


@parametrize("sidecar", [False, True])
def test_mistral_dspark_native_loading(tmp_path, sidecar):
    target, draft = mistral_dspark_case()
    settings = {"model_type": "mistral_large4", "text_config": target.args.to_dict()}
    if sidecar:
        mtp_config = settings["text_config"].pop("mtp_config")
        (tmp_path / "params.json").write_text(json.dumps({"mtp": mtp_config}))
    (tmp_path / "config.json").write_text(json.dumps(settings))
    weights = {"mtp_dspark." + k: v for k, v in tree_flatten(draft.parameters())}
    weights["norm.weight"] = mx.ones((32,))
    mx.save_safetensors(
        str(tmp_path / "consolidated-00001-of-00001.safetensors"), weights
    )
    loaded, kind = load_drafter(str(tmp_path))
    assert kind == "dflash"
    assert loaded.config.target_layer_ids == [0, 2, 3]
    assert loaded.config.block_size == 4
    expected = dict(tree_flatten(draft.parameters()))
    actual = dict(tree_flatten(loaded.parameters()))
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(np.array(actual[key]), np.array(expected[key]))
    from mlx_vlm.speculative.drafters.mistral_large4_dspark.split import (
        MistralLarge4DsparkSplitter,
    )

    separate = MistralLarge4DsparkSplitter().split(
        str(tmp_path), str(tmp_path / "draft")
    )
    extracted, kind = load_drafter(str(separate))
    assert kind == "dflash"
    for key, value in tree_flatten(extracted.parameters()):
        np.testing.assert_array_equal(np.array(value), np.array(expected[key]))
    del weights["mtp_dspark.backbone.mask_embedding"]
    mx.save_safetensors(
        str(tmp_path / "consolidated-00001-of-00001.safetensors"), weights
    )
    with pytest.raises(ValueError):
        load_drafter(str(tmp_path))


def test_mistral_dspark_capture_and_latent_rollback():
    target, draft = mistral_dspark_case()
    ids = mx.array([[1, 2, 3, 4, 5, 6]])
    reference, cache = target.make_cache(), target.make_cache()
    prefix = target(ids[:, :2], cache=cache, capture_layer_ids=[0, 2, 3])
    target(ids[:, :2], cache=reference)
    assert len(prefix.hidden_states) == 3
    captured = []
    # A tap is the residual stream after the named layer, before final norm.
    last = target.model.norm
    probe = target.model(ids[:, :2], capture_layer_ids=[3], capture_sink=captured)
    np.testing.assert_allclose(np.array(probe), np.array(last(captured[0])), atol=1e-6)
    output, transaction = common.verify_forward(
        target, ids[:, 2:], cache, capture_layer_ids=draft.config.target_layer_ids
    )
    mx.eval(output.logits, output.hidden_states)
    transaction.commit(2)
    target(ids[:, 2:4], cache=reference)
    assert all(c.offset == 4 for c in cache)
    a = target(mx.array([[9]]), cache=cache).logits
    b = target(mx.array([[9]]), cache=reference).logits
    np.testing.assert_allclose(np.array(a), np.array(b), atol=2e-5, rtol=2e-5)


def test_mistral_dspark_context_window_and_short_budget():
    target, draft = mistral_dspark_case()
    draft.bind(target)
    hidden = mx.random.normal((1, 9, 96))
    c1, c2 = draft.make_cache(), draft.make_cache()
    sampler = lambda logits: mx.argmax(logits, axis=-1)
    full = draft.draft_block(3, hidden, c1, 4, sampler)
    # Incremental context ingestion retains exactly the same last window.
    draft.draft_block(2, hidden[:, :6], c2, 4, sampler)
    partial = draft.draft_block(3, hidden[:, 6:], c2, 2, sampler)
    np.testing.assert_array_equal(np.array(full[:, :1]), np.array(partial))
    assert [c.offset for c in c1] == [9, 9]
    assert [c.offset for c in c2] == [9, 9]
    for a, b in zip(c1, c2):
        np.testing.assert_allclose(
            np.array(a._temporal_order(a.keys)[..., -4:, :]),
            np.array(b._temporal_order(b.keys)[..., -4:, :]),
            atol=1e-5,
        )


def test_mistral_dspark_recurrent_head_equations():
    _, draft = mistral_dspark_case()
    head = draft.autoregressive_head
    h = mx.random.normal((1, 3, 32))
    tokens = mx.array([3])
    state = None
    reference = np.zeros((1, 8), dtype=np.float32)
    for i in range(3):
        bias, state = head.step(tokens, h[:, i], state)
        embed = np.array(head.embedding.weight)[np.array(tokens)]
        joined = np.concatenate([reference, embed, np.array(h[:, i])], axis=-1)
        joined = joined @ np.array(head.joint_proj.weight).T + np.array(
            head.joint_proj.bias
        )
        gate, candidate, out = np.split(joined, 3, axis=-1)
        gate = 1 / (1 + np.exp(-gate))
        reference = gate * reference + (1 - gate) * np.tanh(candidate)
        expected = np.tanh(out) @ np.array(head.output.weight).T
        np.testing.assert_allclose(np.array(state), reference, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(np.array(bias), expected, atol=1e-6, rtol=1e-5)
        tokens = mx.argmax(bias, axis=-1)


def test_mistral_dspark_batched_drafts_keep_independent_context_positions():
    mx.random.seed(17)
    target, draft = mistral_dspark_case()
    draft.bind(target)
    batched = [draft.make_cache() for _ in range(2)]
    separate = [draft.make_cache() for _ in range(2)]
    sampler = lambda logits: mx.argmax(logits, axis=-1)
    for lengths in ([9, 3], [1, 3], [4, 2]):
        hidden = [mx.random.normal((1, length, 96)) for length in lengths]
        actual = draft.draft_batch([3, 5], hidden, batched, 4, sampler, mx.int32)
        expected = mx.concatenate(
            [
                draft.draft_block(token, h, cache, 4, sampler)
                for token, h, cache in zip([3, 5], hidden, separate)
            ]
        )
        np.testing.assert_array_equal(np.array(actual), np.array(expected))
        for actual_row, expected_row in zip(batched, separate):
            for a, b in zip(actual_row, expected_row):
                assert a.offset == b.offset
                np.testing.assert_allclose(
                    np.array(a.keys), np.array(b.keys), atol=1e-5
                )
                np.testing.assert_allclose(
                    np.array(a.values), np.array(b.values), atol=1e-5
                )


def test_mistral_dspark_ragged_rollback_includes_shared_and_index_only_caches():
    from mlx_vlm.models.mistral_large4.language import LanguageModel

    mx.random.seed(19)
    target, _ = mistral_dspark_case()
    args = target.args
    args.kv_source_layers = [0, 1, 0, 1]
    args.no_rope_layers = [1, 1, 1, 1]
    args.indexer_types = ["full", "full", "full", "shared"]
    target = LanguageModel(args)
    target.eval()
    cache = [c.to_batch([0, 0]) for c in target.make_cache()]
    mx.eval(target(mx.array([[1, 2, 3, 4], [5, 6, 7, 8]]), cache=cache).logits)
    reference = [[c.extract(row) for c in cache] for row in range(2)]
    block = mx.array([[9, 10, 11, 12], [13, 14, 15, 16]])
    out = target(block, cache=cache, speculative_verify=True)
    mx.eval(out.logits)
    out.gdn_states.commit([1, 3])
    for c in cache:
        assert c.offset.tolist() == [5, 7]
        assert c.left_padding.tolist() == [0, 0]
    cache = [type(c).from_state(c.state, c.meta_state) for c in cache]
    assert all(c._ragged and c.offset.tolist() == [5, 7] for c in cache)
    for row, retained in enumerate([1, 3]):
        for index in range(retained):
            mx.eval(
                target(
                    block[row : row + 1, index : index + 1], cache=reference[row]
                ).logits
            )
        actual = target(mx.array([[17]]), cache=[c.extract(row) for c in cache]).logits
        expected = target(mx.array([[17]]), cache=reference[row]).logits
        np.testing.assert_allclose(
            np.array(actual), np.array(expected), atol=5e-5, rtol=5e-5
        )


@parametrize("cancel", [False, True])
@parametrize("sampling", ["greedy", "random", "positioned"])
@parametrize("phased", [False, True])
@parametrize("family", ["mistral", "inkling2"])
def test_dspark_admits_requests_while_batch_is_active(cancel, sampling, phased, family):
    from types import SimpleNamespace

    from mlx_vlm.generate.ar import BatchGenerator
    from mlx_vlm.sample_utils import make_sampler
    from mlx_vlm.server.generation import _PositionedTargetSampler
    from mlx_vlm.utils import StoppingCriteria

    mx.random.seed(23)
    sampler = make_sampler(temp=0.7) if sampling == "random" else None
    if sampling == "positioned":
        sampler = _PositionedTargetSampler(temperature=0.7, top_p=1.0, seed=23)
    if family == "inkling2":
        model, draft = inkling2_dspark_case()
        target = model.language_model
    else:
        target, draft = mistral_dspark_case()
    embed = getattr(target.model, "embed", target.model.embed_tokens)
    generator = BatchGenerator(
        target,
        SimpleNamespace(stopping_criteria=StoppingCriteria([])),
        completion_batch_size=2,
        prefill_batch_size=2,
        prefill_step_size=2,
        draft_model=draft,
        draft_kind="dflash",
        draft_block_size=4,
        sampler=sampler,
        greedy_sampling=sampling == "greedy",
        compute_logprobs=False,
    )
    prompts = [[1, 3, 5, 7], [2, 4], [11, 12, 13]]
    outputs = [[], [], []]

    def insert(rows, limits):
        generator.insert(
            rows,
            max_tokens=limits,
            prompt_kwargs=[{"inputs_embeds": embed(mx.array([p]))} for p in rows],
        )

    insert(prompts[:2], [40, 3])
    added = False
    overlapped = False
    try:
        for _ in range(100):
            if not generator.has_work:
                break
            responses = generator.decode_step() if phased else generator.next()[1]
            if phased:
                generator.prefill_step()
            for response in responses:
                if response.token is not None:
                    outputs[response.uid].append(response.token)
            if not added and len(outputs[0]) >= 2:
                insert(prompts[2:], [6])
                added = True
            if outputs[2] and len(outputs[0]) < 40:
                overlapped = True
                if cancel:
                    assert generator.remove(0)
                    cancel = False
            batch = generator._generation_batch
            assert len(getattr(batch, "_all_uids", batch.uids)) <= 2
        assert not generator.has_work
        assert overlapped
        assert len(outputs[1]) == 3
        assert len(outputs[2]) == 6
    finally:
        generator.close()


@parametrize(
    "family",
    [
        "dflash2",
        "ricursive-dflash2",
        "glimmer-dflash2",
        "dspark-lfm2",
        "mistral",
        "gemma",
        "inkling2",
    ],
)
@parametrize("pause_after", [1, 8])
@parametrize("sampling", [False, True])
@parametrize("phased", [False, True])
def test_speculative_row_resume_preserves_state_and_other_requests(
    family, pause_after, sampling, phased
):
    from mlx_vlm.sample_utils import make_sampler

    mx.random.seed(23)
    if family == "mistral":
        target, draft = mistral_dspark_case()
    elif family == "inkling2":
        model, draft = inkling2_dspark_case()
        target = model.language_model
    elif family == "gemma":
        target, draft = gemma_dflash_case(shared=True)
    else:
        target, draft = dflash_target(family).language_model, dflash_drafter(family)
    generator = BatchGenerator(
        target,
        NS(stopping_criteria=StoppingCriteria([])),
        completion_batch_size=2,
        prefill_batch_size=2,
        prefill_step_size=2,
        draft_model=draft,
        draft_kind="dflash",
        draft_block_size=4,
        sampler=make_sampler(temp=0.7) if sampling else None,
        greedy_sampling=not sampling,
        compute_logprobs=False,
    )
    prompts = [[1, 3, 5, 7], [2, 4]]
    outputs = [[], []]

    def embed(ids):
        if family == "glimmer-dflash2":
            return target.model.embed_norm(target.model.embed_tokens(ids))
        project = getattr(target.model, "embed", target.model.embed_tokens)
        return project(ids) * getattr(target.model, "embed_scale", 1)

    generator.insert(
        prompts,
        max_tokens=32,
        resumable=True,
        prompt_kwargs=[{"inputs_embeds": embed(mx.array([p]))} for p in prompts],
    )

    def step():
        responses = generator.decode_step() if phased else generator.next()[1]
        if phased:
            generator.prefill_step()
        for response in responses:
            if response.token is not None:
                outputs[response.uid].append(response.token)

    try:
        while len(outputs[0]) < pause_after:
            step()
        checkpoint = generator.suspend(0)
        assert generator._generation_batch.uids == [1]
        saved = deepcopy(checkpoint._batch_state.state)
        stopped_count, other_count = map(len, outputs)
        for _ in range(3):
            step()
        assert len(outputs[0]) == stopped_count
        assert len(outputs[1]) > other_count
        for (_, before), (_, after) in zip(
            tree_flatten(saved), tree_flatten(checkpoint._batch_state.state)
        ):
            if isinstance(before, mx.array):
                assert mx.array_equal(before, after).item()
        draft_cache = checkpoint._batch_state.draft_caches[0]
        generator.resume(checkpoint)
        assert generator._generation_batch.uids == [1, 0]
        assert generator._generation_batch._batch_state.draft_caches[-1] is draft_cache
        for _ in range(100):
            if not generator.has_work:
                break
            step()
        assert not generator.has_work
        assert [len(row) for row in outputs] == [32, 32]
        if not sampling:
            for prompt, actual in zip(prompts, outputs):
                cache = target.make_cache()
                inputs, expected = mx.array([prompt]), []
                for _ in range(32):
                    token = mx.argmax(
                        target(inputs, cache=cache).logits[:, -1], axis=-1
                    )
                    expected.append(token.item())
                    inputs = token[:, None]
                assert actual == expected
    finally:
        generator.close()


def mtp_resume_case(family, *, shared=False):
    if family != "gemma":
        target, config = language(family, inference=True)
        return target, mtp_drafter(family, config)
    from mlx_vlm.models.gemma4.config import TextConfig
    from mlx_vlm.models.gemma4.language import LanguageModel
    from mlx_vlm.speculative.drafters.gemma4_assistant import Model, ModelConfig

    config = TextConfig(
        hidden_size=32,
        num_hidden_layers=4 if shared else 2,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        global_head_dim=8,
        vocab_size=64,
        vocab_size_per_layer_input=64,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=2 if shared else 0,
        layer_types=["sliding_attention", "full_attention"] * (2 if shared else 1),
        sliding_window=8,
    )
    return LanguageModel(config), Model(
        ModelConfig(text_config=deepcopy(config), backbone_hidden_size=32, block_size=4)
    )


def gemma_dflash_case(*, shared=False):
    from mlx_vlm.speculative.drafters.qwen3_dflash.config import DFlashConfig
    from mlx_vlm.speculative.drafters.qwen3_dflash.dflash import DFlashDraftModel

    target, _ = mtp_resume_case("gemma", shared=shared)
    return target, DFlashDraftModel(
        DFlashConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=64,
            mask_token_id=63,
            block_size=4,
            num_target_layers=4 if shared else 2,
            target_layer_ids=[0, 3] if shared else [0, 1],
        )
    )


def test_gemma_shared_kv_skips_empty_batch_caches():
    from mlx_vlm.models.cache import BatchRotatingKVCache

    target, _ = mtp_resume_case("gemma", shared=True)
    caches = [BatchRotatingKVCache(8, [0, 0]), BatchKVCache([0, 0]), None, None]
    assert target.shared_kv_from_cache(caches) == {}


@parametrize("lengths", [[4, 7], [12, 10], [5, 5]])
@parametrize("steps", [0, 1, 5, 20])
def test_gemma_shared_kv_views_match_independent_rows(lengths, steps):
    from mlx_vlm import apc

    target, _ = mtp_resume_case("gemma", shared=True)
    rows = [target.make_cache() for _ in lengths]
    for row, length in zip(rows, lengths):
        target(mx.array([list(range(1, length + 1))]), cache=row)
    caches, _ = apc.make_warm_batch_exact_cache_multi(rows, lengths)
    for _ in range(steps):
        target(mx.array([[1], [2]]), cache=caches)
    actual = target.shared_kv_from_cache(caches)
    expected = []
    for index in range(len(rows)):
        row = [entry.extract(index) for entry in caches]
        expected.append(target.shared_kv_from_cache(row))
    for key, tensors in actual.items():
        for index, reference in enumerate(expected):
            for tensor, wanted in zip(tensors, reference[key]):
                length = wanted.shape[2]
                assert mx.array_equal(tensor[index : index + 1, :, :length], wanted)
                assert mx.all(tensor[index, :, length:] == 0)


@parametrize("shared", [False, True])
@parametrize("kind", ["mtp", "dflash"])
def test_gemma_ragged_speculative_commit_matches_independent_rows(shared, kind):
    from mlx_vlm import apc
    from mlx_vlm.speculative.cache_state import SpeculativeCacheTransaction

    mx.random.seed(32)
    target, draft = mtp_resume_case("gemma", shared=shared)
    target.eval()
    references = [target.make_cache(), target.make_cache()]
    prompts = [list(range(1, 14)), list(range(3, 12))]
    for prompt, cache in zip(prompts, references):
        target(mx.array([prompt]), cache=cache)
    caches, _ = apc.make_warm_batch_exact_cache_multi(
        deepcopy(references), list(map(len, prompts))
    )
    assert caches is not None
    for round_index, retained in enumerate(([3, 1], [1, 4], None, [4, 2], [2, 3])):
        tokens = mx.array([[20, 21, 22, 23], [30, 31, 32, 33]]) + round_index
        if kind == "mtp":
            hidden, shared_kv, transaction = target.speculative_verify_hidden(
                tokens, caches
            )
        else:
            output = target(tokens, cache=caches, speculative_verify=True)
            transaction = output.gdn_states
        assert isinstance(transaction, SpeculativeCacheTransaction)
        if retained is None:
            transaction.abort()
        else:
            transaction.commit(retained)
            committed_shared = target.shared_kv_from_cache(caches)
            for row, count in enumerate(retained):
                for i in range(count):
                    target(tokens[row : row + 1, i : i + 1], cache=references[row])
                if kind == "mtp":
                    # The assistant must see the same committed context as a
                    # standalone request, including after window rotation.
                    position = references[row][0].offset
                    draft.reset(target)
                    mtp.MTPBatch._bind_shared(
                        NS(draft=draft, position=position),
                        committed_shared,
                        row,
                        None,
                    )
                    inputs = mx.concatenate(
                        [
                            target.model.embed_tokens(mx.array([[42]]))
                            * target.model.embed_scale,
                            target.speculative_draft_hidden(
                                hidden[row : row + 1, count - 1 : count]
                            ),
                        ],
                        axis=-1,
                    )
                    positions = mx.array([[position - 1]])
                    _, actual_draft = draft(inputs, draft._shared_kv, positions)
                    reference_kv = mtp._mtp_shared_kv_from_prompt_cache(
                        NS(
                            model=NS(layers=target.model.layers[: len(references[row])])
                        ),
                        references[row],
                    )
                    draft.set_shared_kv(
                        reference_kv, kv_offset=position, kv_valid_len=position
                    )
                    _, expected_draft = draft(inputs, draft._shared_kv, positions)
                    assert mx.allclose(actual_draft, expected_draft, atol=2e-5).item()
        probe = mx.array([[42], [43]])
        actual = target(probe, cache=caches).logits
        for row in range(2):
            expected = target(probe[row : row + 1], cache=references[row]).logits
            assert mx.allclose(actual[row : row + 1], expected, atol=2e-5).item()
            assert (
                mx.argmax(actual[row, -1]).item() == mx.argmax(expected[0, -1]).item()
            )
            assert caches[0].offset[row].item() == references[row][0].offset


def test_mtp_ragged_acceptance_respects_remaining_token_budgets(monkeypatch):
    target, draft = mtp_resume_case("gemma")
    verify = mtp._mtp_verify_target

    def accept_all(model, inputs, *args, **kwargs):
        result = verify(model, inputs, *args, **kwargs)
        # Guarantee acceptance at the boundary where one row has one token
        # left and its peer can still emit an entire speculative round.
        result.target_tokens = mx.concatenate([inputs[:, 1:], inputs[:, :1]], axis=1)
        return result

    monkeypatch.setattr(mtp, "_mtp_verify_target", accept_all)
    commits = []
    commit = mtp.commit_speculative_round

    def observe_commit(model, caches, transaction, accepted, block_size):
        commits.append(list(accepted))
        return commit(model, caches, transaction, accepted, block_size)

    monkeypatch.setattr(mtp, "commit_speculative_round", observe_commit)
    generator = BatchGenerator(
        target,
        NS(stopping_criteria=StoppingCriteria([])),
        completion_batch_size=2,
        prefill_batch_size=2,
        draft_model=draft,
        draft_kind="mtp",
        draft_block_size=4,
        greedy_sampling=True,
        compute_logprobs=False,
    )
    prompts = [[1, 3], [2, 4]]
    generator.insert(
        prompts,
        max_tokens=[2, 5],
        prompt_kwargs=[
            {
                "inputs_embeds": target.model.embed_tokens(mx.array([p]))
                * target.model.embed_scale
            }
            for p in prompts
        ],
    )
    counts = [0, 0]
    try:
        while generator.has_work:
            _, responses = generator.next()
            for response in responses:
                counts[response.uid] += response.token is not None
        assert counts == [2, 5]
        assert [0, 1] in commits
    finally:
        generator.close()


@parametrize("family", ["qwen", "glm", "deepseek", "gemma", "ling"])
@parametrize("pause_after", [1, 8])
@parametrize("sampling", [False, True, "positioned"])
@parametrize("phased", [False, True])
def test_mtp_shared_resume_preserves_rows(
    family, pause_after, sampling, monkeypatch, phased
):
    from mlx_vlm.models.cache import cache_nbytes
    from mlx_vlm.sample_utils import make_sampler
    from mlx_vlm.server.generation import _PositionedTargetSampler

    mx.random.seed(23)
    target, draft = mtp_resume_case(family)
    target.eval()
    draft.eval()
    widths = []
    verify = mtp._mtp_verify_target

    def observe(model, inputs, *args, **kwargs):
        widths.append(inputs.shape[0])
        return verify(model, inputs, *args, **kwargs)

    monkeypatch.setattr(mtp, "_mtp_verify_target", observe)
    sampler = make_sampler(temp=0.7) if sampling else None
    if sampling == "positioned":
        sampler = _PositionedTargetSampler(temperature=0.7, top_p=1.0, seed=23)
    generator = BatchGenerator(
        target,
        NS(stopping_criteria=StoppingCriteria([])),
        completion_batch_size=3,
        prefill_batch_size=2,
        prefill_step_size=16,
        draft_model=draft,
        draft_kind="mtp",
        draft_block_size=4,
        sampler=sampler,
        greedy_sampling=not sampling,
        compute_logprobs=False,
    )
    prompts = [[1, 3, 5, 7], [2, 4, 6, 8] if family == "glm" else [2, 4]]
    outputs = [[], [], []]
    generator.insert(
        prompts,
        max_tokens=32,
        resumable=True,
        prompt_kwargs=[
            {
                "inputs_embeds": target.model.embed_tokens(mx.array([p]))
                * getattr(target.model, "embed_scale", 1)
            }
            for p in prompts
        ],
    )

    def step():
        responses = generator.decode_step() if phased else generator.next()[1]
        if phased:
            generator.prefill_step()
        for response in responses:
            if response.token is not None:
                outputs[response.uid].append(response.token)

    try:
        while len(outputs[0]) < pause_after:
            step()
        for _ in range(2):
            checkpoint = generator.suspend(0)
            assert generator._generation_batch.uids == [1]
            state = checkpoint._batch_state
            saved = deepcopy(state.rows[0].state)
            row = state.rows[0]
            assert row.draft is not draft
            if family != "gemma" and pause_after == 1:
                position = row.draft._next_position
                if isinstance(position, mx.array):
                    position = position.item()
                assert position == row.position
            # Session copies share weight arrays, not mutable draft state.
            weights = dict(tree_flatten(draft.parameters()))
            for name, array in tree_flatten(row.draft.parameters()):
                if name in weights and not name.startswith("_"):
                    assert array is weights[name]
            assert cache_nbytes(state) >= cache_nbytes(row.state) > 0
            stopped, other = len(outputs[0]), len(outputs[1])
            for _ in range(2):
                step()
            assert len(outputs[0]) == stopped
            assert len(outputs[1]) > other
            for (_, before), (_, after) in zip(
                tree_flatten(saved), tree_flatten(row.state)
            ):
                if isinstance(before, mx.array):
                    assert mx.array_equal(before, after).item()
            generator.resume(checkpoint)
            assert generator._generation_batch.uids == [1, 0]
            assert generator._generation_batch._batch_state.rows[-1] is row
            widths.clear()
            step()
            assert 2 in widths
        for _ in range(100):
            if not generator.has_work:
                break
            step()
        assert not generator.has_work
        assert [len(row) for row in outputs[:2]] == [32, 32]
        if not sampling:
            for prompt, actual in zip(prompts, outputs):
                cache = target.make_cache()
                target._rope_deltas = None
                target._position_ids = None
                inputs, expected = mx.array([prompt]), []
                for _ in range(32):
                    token = mx.argmax(
                        target(inputs, cache=cache).logits[:, -1], axis=-1
                    )
                    expected.append(token.item())
                    inputs = token[:, None]
                assert actual == expected
    finally:
        generator.close()


@parametrize("family", ["qwen", "gemma"])
def test_mtp_resume_joins_new_requests_after_all_rows_paused(family, monkeypatch):
    mx.random.seed(23)
    target, draft = mtp_resume_case(family)
    target.eval()
    draft.eval()
    widths = []
    verify = mtp._mtp_verify_target

    def observe(model, inputs, *args, **kwargs):
        widths.append(inputs.shape[0])
        return verify(model, inputs, *args, **kwargs)

    monkeypatch.setattr(mtp, "_mtp_verify_target", observe)
    generator = BatchGenerator(
        target,
        NS(stopping_criteria=StoppingCriteria([])),
        completion_batch_size=3,
        prefill_batch_size=2,
        prefill_step_size=2,
        draft_model=draft,
        draft_kind="mtp",
        draft_block_size=4,
        greedy_sampling=True,
        compute_logprobs=False,
    )
    prompts = [[1, 3, 5, 7], [2, 4, 6, 8, 10], [3, 5]]
    outputs = [[], [], []]

    def insert(rows):
        generator.insert(
            rows,
            max_tokens=24,
            resumable=True,
            prompt_kwargs=[
                {
                    "inputs_embeds": target.model.embed_tokens(mx.array([p]))
                    * getattr(target.model, "embed_scale", 1)
                }
                for p in rows
            ],
        )

    def step():
        _, responses = generator.next()
        for response in responses:
            if response.token is not None:
                outputs[response.uid].append(response.token)

    try:
        insert(prompts[:1])
        while len(outputs[0]) < 4:
            step()
        checkpoint = generator.suspend(0)
        assert not generator.has_work
        saved = deepcopy(checkpoint._batch_state.rows[0].state)
        insert(prompts[1:])
        while min(len(outputs[1]), len(outputs[2])) < 2:
            step()
        for (_, before), (_, after) in zip(
            tree_flatten(saved), tree_flatten(checkpoint._batch_state.rows[0].state)
        ):
            if isinstance(before, mx.array):
                assert mx.array_equal(before, after).item()
        generator.resume(checkpoint)
        widths.clear()
        step()
        assert 3 in widths
        assert generator.remove(2)
        cancelled = len(outputs[2])
        for _ in range(100):
            if not generator.has_work:
                break
            step()
        assert not generator.has_work
        assert list(map(len, outputs)) == [24, 24, cancelled]
        for prompt, actual in zip(prompts[:2], outputs[:2]):
            cache = target.make_cache()
            target._rope_deltas = target._position_ids = None
            inputs, expected = mx.array([prompt]), []
            for _ in range(24):
                token = greedy(target(inputs, cache=cache).logits[:, -1])
                expected.append(token.item())
                inputs = token[:, None]
            assert actual == expected
    finally:
        generator.close()


@parametrize("dtype", [mx.float16, mx.bfloat16])
@parametrize(
    "batch,length",
    [
        (2, 1),
        (2, 4),
        (3, 3),
        (3, 4),
        (4, 4),
        (5, 3),
        (6, 3),
        (8, 4),
        (13, 2),
        (15, 2),
        (15, 4),
    ],
)
def test_mistral_dspark_wide_projection_matches_native_decode(dtype, batch, length):
    from mlx_vlm.models.mistral_large4.verify_kernel import native_wide_linear

    mx.random.seed(71)
    # Include non-tile-aligned output and input tails as well as a large K.
    for k, n in [(68, 61), (128, 131), (2048, 256), (512, 6144)]:
        weight = mx.random.normal((n, k)).astype(dtype)
        x = mx.random.normal((batch, length, k)).astype(dtype)
        actual = native_wide_linear(weight, x)
        if actual is None:
            pytest.skip("Native wide-GEMV is unavailable on this device")
        expected = mx.concatenate(
            [mx.contiguous(x[:, t : t + 1]) @ weight.T for t in range(length)], axis=1
        )
        equal(actual, expected)
        if n == 6144:
            parts = [native_wide_linear(w, x) for w in mx.split(weight, 2)]
            equal(mx.concatenate(parts, axis=-1), expected)


@parametrize("dtype", [mx.float32, mx.bfloat16])
@parametrize("batch", [1, 2])
def test_mistral_dspark_verifier_matches_decode(dtype, batch):
    target, draft = mistral_dspark_case()
    target.set_dtype(dtype)
    prompt = mx.array([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]][:batch])
    block = mx.array([[7, 8, 9, 10], [10, 9, 8, 7]][:batch])
    caches = [target.make_cache(), target.make_cache()]
    if batch > 1:
        caches = [[c.to_batch([0] * batch) for c in entries] for entries in caches]
    for cache in caches:
        mx.eval(target(prompt, cache=cache).logits)
    ordinary = [
        target(block[:, i : i + 1], cache=caches[0], capture_layer_ids=[0, 2, 3])
        for i in range(4)
    ]
    output = target(
        block, cache=caches[1], capture_layer_ids=[0, 2, 3], speculative_verify=True
    )
    expected = mx.concatenate([x.logits for x in ordinary], axis=1)
    np.testing.assert_allclose(
        np.array(output.logits.astype(mx.float32)),
        np.array(expected.astype(mx.float32)),
        atol=0.04 if dtype == mx.bfloat16 else 2e-5,
        rtol=0.02 if dtype == mx.bfloat16 else 2e-5,
    )
    np.testing.assert_array_equal(
        np.array(mx.argmax(output.logits, axis=-1)),
        np.array(mx.argmax(expected, axis=-1)),
    )
    output.gdn_states.commit(2)
    for cache in caches[0]:
        cache.trim(2)
    next_token = mx.array([[12], [13]][:batch])
    actual = target(next_token, cache=caches[1]).logits
    reference = target(next_token, cache=caches[0]).logits
    np.testing.assert_allclose(
        np.array(actual.astype(mx.float32)),
        np.array(reference.astype(mx.float32)),
        atol=0.04 if dtype == mx.bfloat16 else 2e-5,
        rtol=0.02 if dtype == mx.bfloat16 else 2e-5,
    )


@parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@parametrize("batch", [2, 5])
def test_mistral_dspark_projection_preserves_singleton_row(dtype, batch):
    from mlx_vlm.models.mistral_large4 import speculative_verifier as verifier
    from mlx_vlm.models.mistral_large4.language import decode_linear

    mx.random.seed(83)
    for k, n in [(6144, 512), (512, 6144)]:
        module = nn.Linear(k, n, bias=False)
        module.weight = mx.random.normal((n, k)).astype(dtype)
        module.eval()
        inputs = mx.random.normal((batch, 4, k)).astype(dtype)
        if verifier.native_wide_linear(module.weight, inputs) is None:
            pytest.skip("Native wide-GEMV is unavailable on this device")
        equal(
            verifier.linear(module, inputs[-1:]), verifier.linear(module, inputs)[-1:]
        )
        ordinary = mx.concatenate(
            [decode_linear(module, inputs[-1:, t : t + 1]) for t in range(4)], axis=1
        )
        equal(verifier.linear(module, inputs[-1:]), ordinary)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@parametrize("prefix,topk", [(3, 2048), (127, 2048), (255, 2048), (127, 128)])
@parametrize("padding", [0, 3])
def test_mistral_dspark_verifier_preserves_singleton_row(prefix, topk, padding):
    from mlx_vlm.models.mistral_large4 import speculative_verifier as verifier

    mx.random.seed(79)
    model, _ = mistral_dspark_case()
    model.set_dtype(mx.bfloat16)
    if (
        verifier.native_wide_linear(
            model.lm_head.weight, mx.zeros((2, 1, model.args.hidden_size), mx.bfloat16)
        )
        is None
    ):
        pytest.skip("Native wide-GEMV is unavailable on this device")
    for layer in model.layers:
        if layer.attention.indexer is not None:
            layer.attention.indexer.topk = topk
    batched = [c.to_batch([0, padding]) for c in model.make_cache()]
    mx.eval(model(mx.random.randint(1, 60, (2, prefix)), cache=batched).logits)
    single = deepcopy(batched)
    for c in single:
        c.filter(mx.array([1], mx.int32))

    # Compare the same inputs and evolving accepted cache, not free-running text.
    for _ in range(3):
        inputs = mx.random.randint(1, 60, (2, 4))
        bh, bn, bt = verifier.verify_hidden(model, inputs, batched, [0, 1, 2, 3])
        sh, sn, st = verifier.verify_hidden(model, inputs[1:], single, [0, 1, 2, 3])
        equal(sh, [h[1:] for h in bh])
        equal(verifier.verify_logits(model, sn), verifier.verify_logits(model, bn)[1:])
        bt.commit([2, 2])
        st.commit([2])
        for b, s in zip(batched, single):
            b, s = b.extract(1), s.extract(0)
            equal(b.state, s.state)
            assert b.meta_state == s.meta_state


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@parametrize("prefix,topk", [(3, 2048), (127, 2048), (255, 2048), (127, 128)])
@parametrize("batch,length", [(1, 1), (1, 4), (2, 1), (2, 4), (8, 2), (8, 4)])
@parametrize("ragged", [False, True])
def test_mistral_dspark_verifier_preserves_hidden_logits_and_cache(
    prefix, topk, batch, length, ragged
):
    from mlx_vlm.models.mistral_large4 import speculative_verifier as verifier

    mx.random.seed(79)
    model, _ = mistral_dspark_case()
    model.set_dtype(mx.bfloat16)
    for layer in model.layers:
        if layer.attention.indexer is not None:
            layer.attention.indexer.topk = topk
    initial = [c.to_batch([i % 3 for i in range(batch)]) for c in model.make_cache()]
    ids = mx.random.randint(1, 60, (batch, prefix))
    mx.eval(model(ids, cache=initial).logits)
    if ragged:
        for c in initial:
            c._ragged = True
            c.offset -= mx.arange(batch) % 3
    ids = mx.random.randint(1, 60, (batch, length))
    reference_cache, actual_cache = deepcopy(initial), deepcopy(initial)
    ordinary = [
        model(ids[:, t : t + 1], cache=reference_cache, capture_layer_ids=[0, 1, 2, 3])
        for t in range(length)
    ]
    expected_hidden = [
        mx.concatenate([r.hidden_states[i] for r in ordinary], axis=1) for i in range(4)
    ]
    expected_logits = mx.concatenate([r.logits for r in ordinary], axis=1)
    hidden, norm, transaction = verifier.verify_hidden(
        model, ids, actual_cache, [0, 1, 2, 3]
    )
    logits = verifier.verify_logits(model, norm)
    equal(hidden, expected_hidden)
    equal(logits, expected_logits)
    equal([c.state for c in actual_cache], [c.state for c in reference_cache])
    transaction.abort()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
def test_mistral_dspark_expert_scales_refresh_without_serializing_runtime_state():
    from mlx_vlm.models.mistral_large4 import speculative_verifier as verifier
    from mlx_vlm.models.mistral_large4.config import TextConfig
    from mlx_vlm.models.mistral_large4.language import MoE
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear

    model, _ = mistral_dspark_case()
    ffn = MoE(
        TextConfig(
            hidden_size=512,
            moe_intermediate_size=512,
            n_routed_experts=8,
            expert_start=0,
            expert_end=4,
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
    ffn.group = object()
    model.layers[0].feed_forward = ffn
    first = verifier._expert_parameters(model, mx.bfloat16)
    second = verifier._expert_parameters(model, mx.bfloat16)
    assert all(a is b for a, b in zip(first[id(ffn)][2], second[id(ffn)][2]))
    assert "_verification_scales" not in model.parameters()
    ffn.experts.w1.weight_scale_2 = mx.array([0.5, 1.0, 2.0, 1.5])
    third = verifier._expert_parameters(model, mx.bfloat16)
    equal(third[id(ffn)][2][0], first[id(ffn)][2][0] * 2)
    assert third[id(ffn)][2][0] is not first[id(ffn)][2][0]
    assert third[id(ffn)][2][1] is first[id(ffn)][2][1]
    ffn.experts.w1.weight = mx.zeros_like(ffn.experts.w1.weight)
    fourth = verifier._expert_parameters(model, mx.bfloat16)
    assert fourth[id(ffn)][0][0] is ffn.experts.w1.weight
    assert fourth[id(ffn)][2][0] is third[id(ffn)][2][0]


def test_mistral_dspark_cpu_verification_uses_portable_fallback():
    with mx.stream(mx.cpu):
        model, _ = mistral_dspark_case()
        cache = [c.to_batch([0, 0]) for c in model.make_cache()]
        mx.eval(model(mx.array([[1, 2, 3], [3, 2, 1]]), cache=cache).logits)
        expected_cache = deepcopy(cache)
        ids = mx.array([[4, 5], [5, 4]])
        expected = mx.concatenate(
            [model(ids[:, t : t + 1], cache=expected_cache).logits for t in range(2)],
            axis=1,
        )
        result = model(ids, cache=cache, speculative_verify=True)
        equal(result.logits, expected, atol=2e-5, rtol=2e-5)
        result.gdn_states.abort()


@parametrize("temperature", [0, 0.7])
@parametrize("prefill_step_size", [None, 2])
def test_mistral_dspark_standard_generation(
    temperature, prefill_step_size, monkeypatch
):
    lm, draft = mistral_dspark_case()
    calls = []
    forward = type(lm).__call__

    def record(self, inputs, *args, **kwargs):
        calls.append(inputs.shape[1])
        return forward(self, inputs, *args, **kwargs)

    monkeypatch.setattr(type(lm), "__call__", record)
    model = NS(
        language_model=lm,
        get_input_embeddings=lambda ids, *args, **kwargs: InputEmbeddingsFeatures(
            inputs_embeds=lm.model.embed_tokens(ids)
        ),
    )
    options = dict(temperature=temperature, prefill_step_size=prefill_step_size)
    expected = generated(model, **options)
    calls.clear()
    actual = generated(model, draft, **options)
    # Preserve the ordinary prefill boundary, including the final singleton.
    prefix = [2, 1, 1] if prefill_step_size else [4]
    assert calls[: len(prefix)] == prefix
    assert actual == expected
    assert draft.draft_lens and sum(draft.draft_lens) > 0
    assert generated(model, draft, **options) == expected


@parametrize("family", ["mistral", "inkling"])
@parametrize("entrypoint", ["step", "stream"])
def test_dspark_generation_stays_on_one_stream(family, entrypoint, monkeypatch):
    from mlx_vlm.generate.common import generation_stream

    if family == "mistral":
        lm, draft = mistral_dspark_case()
        model = NS(
            language_model=lm,
            get_input_embeddings=lambda ids, *args, **kwargs: InputEmbeddingsFeatures(
                inputs_embeds=lm.model.embed_tokens(ids)
            ),
        )
    else:
        model, draft = inkling2_dspark_case()
        lm = model.language_model

    seen = {}
    with mx.stream(generation_stream):
        expected_stream = mx.default_stream(mx.default_device())

    def observe(cls, name):
        original = getattr(cls, name)

        def call(self, *args, **kwargs):
            stream = mx.default_stream(mx.default_device())
            seen.setdefault(name, []).append(stream)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, call)

    observe(type(lm), "__call__")
    stages = ["reset", "draft_block"]
    if family == "mistral":
        stages.append("prepare_target_hidden")
    for name in stages:
        observe(type(draft), name)

    expected = generated(model)
    caller_stream = mx.new_stream(mx.default_device())
    with mx.stream(caller_stream):
        if entrypoint == "step":
            actual = generated(model, draft)
        else:
            from mlx_vlm.generate import dispatch
            from mlx_vlm.tests.test_generate import MockProcessor

            prepare = dispatch._prepare_generation_inputs

            def prepare_inputs(*args, **kwargs):
                seen.setdefault("prepare_inputs", []).append(
                    mx.default_stream(mx.default_device())
                )
                return prepare(*args, **kwargs)

            monkeypatch.setattr(dispatch, "_prepare_generation_inputs", prepare_inputs)
            processor = MockProcessor()
            processor.tokenizer.stopping_criteria = lambda token: False
            if family == "mistral":
                model.config = NS(model_type="mistral_large4", eos_token_id=[])
            iterator = dispatch.stream_generate(
                model,
                processor,
                "",
                input_ids=mx.array([[1, 2, 3, 4]]),
                pixel_values=None,
                mask=None,
                max_tokens=12,
                temperature=0,
                seed=41,
                prefill_step_size=None,
                draft_model=draft,
                draft_kind="dflash",
            )
            for result in iterator:
                assert mx.default_stream(mx.default_device()) == caller_stream
            actual = result.token_ids
            stages.append("prepare_inputs")
        assert mx.default_stream(mx.default_device()) == caller_stream
    assert actual == expected
    assert set(seen) == {"__call__", *stages}
    assert all(
        stream == expected_stream for streams in seen.values() for stream in streams
    )


def test_mistral_dspark_greedy_matches_bf16_logprob_ties():
    target, _ = mistral_dspark_case()
    target.set_dtype(mx.bfloat16)
    target.lm_head.weight = mx.zeros_like(target.lm_head.weight)
    target.lm_head.weight[1, 0] = 1e-4
    hidden = mx.zeros((1, 4, 32), dtype=mx.bfloat16)
    hidden[..., 0] = 1
    from mlx_vlm.models.mistral_large4.speculative_verifier import verify_logits

    logits = verify_logits(target, hidden)
    assert mx.argmax(logits, axis=-1).tolist() == [[1, 1, 1, 1]]
    # Subtraction rounds these nearby logits to a BF16 tie in generate_step.
    assert target.speculative_argmax_from_hidden(hidden).tolist() == [[0, 0, 0, 0]]


def module(name):
    return importlib.import_module("mlx_vlm." + name)


def values(name=None, **overrides):
    return deepcopy(TINY_DEFAULTS | (DATA[name] if name else {}) | overrides)


def language(family, *, inference=False, **overrides):
    name = TINY_MODELS[family]["module"]
    config = tiny_config(family, "inference" if inference else "language", **overrides)
    if family == "qwen":
        outer = NS(
            model_type=name,
            text_config=config,
            vision_config=NS(spatial_merge_size=2),
            image_token_id=30,
            video_token_id=29,
            vision_start_token_id=28,
        )
        return module(f"models.{name}.language").LanguageModel(config, outer), config
    return module(f"models.{name}.language").LanguageModel(config), config


def dflash_target(family):
    if family == "ricursive-dflash2":
        arch = module("models.ricursive")
        target = arch.Model(build_config(arch, model_case("ricursive")["config"]))
        target.set_dtype(mx.bfloat16)
        target.eval()
        return target
    if family in ("dflash2", "dspark-qwen"):
        model, _ = language("qwen")
        model.set_dtype(mx.bfloat16)

        def embeddings(input_ids, pixel_values=None, mask=None, **kwargs):
            positions, deltas = model.get_rope_index(input_ids, attention_mask=mask)
            return InputEmbeddingsFeatures(
                inputs_embeds=model.model.embed_tokens(input_ids),
                position_ids=positions,
                rope_deltas=deltas,
            )

        return NS(language_model=model, get_input_embeddings=embeddings)
    if family.startswith("dspark-lfm"):
        config = values(family.removeprefix("dspark-"))
        arch = module("models." + config["model_type"])
    else:
        arch = module("models.muse_glimmer")
        config = dict(
            text_config=values(
                "glimmer",
                layer_types=["sliding_attention", "full_attention"],
                layer_rope_theta=[10000.0, 0],
            ),
            vision_config=DATA["glimmer_vision"]
            | (
                dict(use_ij_pos_encoding=True, video_compression_ratio=4)
                if family == "glimmer-dflash2"
                else {}
            ),
            image_token_id=7,
            video_token_id=6,
            out_hidden_size=32,
            projector_hidden_size=16,
        )
    return arch.Model(build_config(arch, config))


def dflash_config(family):
    config = values("glimmer" if family == "glimmer" else "dflash")
    config.update(deepcopy(DATA["dflash_variants"][family]))
    if family.startswith("dspark-lfm"):
        del config["num_target_layers"]
    return config


def dflash_drafter(family):
    config = dflash_config(family)
    arch, name = get_model_and_args(config)
    expected = (
        "dflash2"
        if family.endswith("dflash2")
        else "muse_glimmer_assistant" if family == "glimmer" else "dspark"
    )
    assert name == expected
    drafter = arch.Model(arch.ModelConfig.from_dict(config))
    if family == "ricursive-dflash2":
        drafter.set_dtype(mx.bfloat16)
        drafter.eval()
    return drafter


def mtp_drafter(family, config):
    arch = module(f"speculative.drafters.{TINY_MODELS[family]['module']}_mtp")
    config.mtp_num_hidden_layers = 1
    drafter = arch.Model(arch.ModelConfig(text_config=config, block_size=4))
    drafter.prefer_requested_block_size = True
    return drafter


def native_speculative_checkpoint(family):
    deepseek = family == "deepseek_v4"
    cfg = (
        tiny_config("deepseek").to_dict()
        if deepseek
        else deepcopy(DATA["glm4_checkpoint"])
    )
    cfg["model_type"] = family
    if deepseek:
        weights = {
            f"mtp.0.{key}.weight": mx.zeros((4, 4), dtype=mx.uint8)
            for key in ("e_proj", "attn.wq_a")
        }
        weights.update(
            {key.replace(".weight", ".scale"): mx.ones((1, 1)) for key in list(weights)}
        )
        weights["mtp.0.enorm.weight"] = mx.ones((cfg["hidden_size"],))
        for expert in range(cfg["n_routed_experts"]):
            for proj in ("w1", "w2", "w3"):
                key = f"mtp.0.ffn.experts.{expert}.{proj}"
                weights[key + ".weight"] = mx.full((4, 16), expert, dtype=mx.uint8)
                weights[key + ".scale"] = mx.ones((4, 1), dtype=mx.uint8)
        weights["mtp.0.ffn.gate.bias"] = mx.zeros((cfg["n_routed_experts"],))
        weights["mtp.0.hc_attn_fn"] = mx.ones((2, 2))
        weights["mtp.0.hc_head_scale"] = mx.ones((1,))
    else:
        shapes = deepcopy(DATA["glm4_checkpoint_shapes"])
        for expert in ["shared_experts", "experts.0", "experts.1"]:
            for proj in ("gate", "up", "down"):
                shapes[f"mlp.{expert}.{proj}_proj"] = (
                    (8, 4) if proj == "down" else (4, 8)
                )
        weights = {
            f"model.layers.2.{key}.weight": mx.zeros(shape)
            for key, shape in shapes.items()
        }
        weights["model.layers.2.mlp.gate.e_score_correction_bias"] = mx.ones((2,))
        weights["model.layers.2.self_attn.rotary_emb.inv_freq"] = mx.ones((2,))
    return cfg, weights


class TransactionTarget:
    def __init__(self, token):
        self.token, self.transaction = token, None

    def __call__(self, inputs, cache, **kwargs):
        batch, length = inputs.shape
        self.transaction = start_speculative_cache(cache, length)
        states = cache[0][0][:, None] + mx.arange(1, length + 1)[None, :, None]
        cache[0][0] = states[:, -1]
        cache[0].record_speculative_states(0, states[:, :-1], states[:, -1])
        kv = mx.zeros((batch, 1, length, 1))
        cache[1].update_and_fetch(kv, kv)
        return LanguageModelOutput(
            logits=mx.broadcast_to(mx.eye(8)[self.token], (batch, length, 8)),
            hidden_states=[mx.zeros((batch, length, 4))],
            shared_kv_states={},
            gdn_states=self.transaction,
        )

    def speculative_verify_logits(self, inputs, cache, sampler):
        output = self(inputs, cache)
        try:
            return (
                output.hidden_states[0],
                {},
                output.gdn_states,
                sampler(output.logits),
            )
        except BaseException:
            output.gdn_states.abort()
            raise

    def rollback_speculative_cache(self, *args):
        raise AssertionError("transactions must own cache commit")


class TransactionDrafter:
    prefer_requested_block_size = True

    def __init__(self):
        self.config = NS(block_size=2, target_layer_ids=[0])
        self.accept_lens, self.draft_lens = [], []

    def reset(self, model, left_padding=None):
        return []

    def make_cache(self):
        return []

    def set_shared_kv(self, *args, **kwargs):
        pass

    def draft_block(
        self, bonus, hidden, cache, block_size, sampler, token_dtype, **kwargs
    ):
        return mx.full((hidden.shape[0], block_size - 1), 4, dtype=token_dtype)


def equal(actual, expected, **tolerance):
    comparisons = []

    def collect(actual, expected):
        if isinstance(actual, dict):
            assert actual.keys() == expected.keys()
            for key in actual:
                collect(actual[key], expected[key])
        elif isinstance(actual, (list, tuple)):
            assert len(actual) == len(expected)
            for a, b in zip(actual, expected):
                collect(a, b)
        elif actual is None or expected is None:
            assert actual is expected
        else:
            compare = mx.allclose if tolerance else mx.array_equal
            comparisons.append(compare(actual, expected, **tolerance))

    collect(actual, expected)
    mx.eval(comparisons)
    for index, comparison in enumerate(comparisons):
        assert comparison.item(), f"comparison {index}"


def greedy(logits):
    return mx.argmax(logits, axis=-1)


def generated(target, drafter=None, *, seed=41, temperature=0, prefill_step_size=None):
    if seed is None:
        mx.random.seed(47)
    options = {} if drafter is None else dict(draft_model=drafter, draft_kind="dflash")
    return [
        int(token.item()) if hasattr(token, "item") else int(token)
        for token, _ in generate_step(
            mx.array([[1, 2, 3, 4]]),
            target,
            None,
            None,
            max_tokens=24 if seed is None else 12,
            temperature=temperature,
            seed=seed,
            prefill_step_size=prefill_step_size,
            **options,
        )
    ]


@parametrize(
    "family",
    [
        "dflash2",
        "ricursive-dflash2",
        "glimmer-dflash2",
        "glimmer",
        "dspark-lfm2",
        "dspark-lfm2-moe",
        "dspark-qwen",
    ],
)
@parametrize("temperature,seed", [(0, 41), (0.5, 41), (1.0, 41), (0.7, None)])
def test_generation_and_request_reset(family, temperature, seed):
    mx.random.seed(37)
    target, drafter = dflash_target(family), dflash_drafter(family)
    mx.eval(target.language_model.parameters(), drafter.parameters())
    validate_drafter_compatibility(target, drafter, "dflash")
    expected = generated(target, temperature=temperature, seed=seed)
    for _ in range(2):
        assert (
            generated(target, drafter, temperature=temperature, seed=seed) == expected
        )
        assert drafter.draft_lens
        assert 999 not in drafter.accept_lens + drafter.draft_lens
        drafter.accept_lens.append(999)
        drafter.draft_lens.append(999)


def test_muse_glimmer_dflash2_keeps_full_capture_with_last_logit():
    mx.random.seed(37)
    target = dflash_target("glimmer-dflash2")
    draft = dflash_drafter("glimmer-dflash2")
    draft.bind(target)
    assert draft.embed_tokens is target.language_model.model.embed_tokens
    assert draft.lm_head is target.language_model.lm_head
    ids = mx.array([[1, 2, 3]])
    output = target(
        ids, capture_layer_ids=draft.config.target_layer_ids, logits_to_keep=1
    )
    assert output.logits.shape == (1, 1, 64)
    assert [h.shape for h in output.hidden_states] == [(1, 3, 16)] * 2
    assert generated(target, draft, prefill_step_size=2) == generated(target)


def test_ricursive_dflash_capture_order_and_shared_weights():
    mx.random.seed(53)
    target = dflash_target("ricursive-dflash2")
    model = target.language_model
    drafter = dflash_drafter("ricursive-dflash2")
    drafter.bind(target)
    assert drafter.embed_tokens is model.model.embed_tokens
    assert drafter.lm_head is model.lm_head
    # The released drafter shares the raw embedding table, before target scaling.
    assert drafter.embed_scale == 1.0
    ids = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
    actual = model(ids, capture_layer_ids=[4, 0, 2])
    captured = model(ids, capture_layer_ids=list(range(5))).hidden_states
    equal(actual.hidden_states, [captured[index] for index in [4, 0, 2]])
    for invalid in ([0, 0], [-1], [5], [True]):
        with pytest.raises(ValueError, match="capture_layer_ids"):
            model(ids, capture_layer_ids=invalid)


@parametrize("layer_index", [0, 1])
def test_ricursive_dflash_no_rope_and_four_tap_convolution(layer_index):
    drafter = dflash_drafter("ricursive-dflash2")
    layer = drafter.layers[layer_index]
    calls = []

    def rope(x, offset=0):
        calls.append(offset)
        return drafter.rope(x, offset=offset)

    assert drafter.config.no_rope_layers == [1]
    assert layer.attention_conv.base_kernel.shape == (2, 4, 64)
    output = layer(
        mx.ones((1, 3, 64), dtype=mx.bfloat16),
        mx.ones((1, 6, 64), dtype=mx.bfloat16),
        rope,
        KVCache(),
    )
    assert mx.isfinite(output).all().item()
    assert len(calls) == (3 if layer_index == 0 else 0)


@parametrize("quantized_weights", [False, True])
@parametrize("batch", [1, 2])
@parametrize("prefix,length", [(0, 3), (7, 10)])
def test_ricursive_dflash_verification_and_rotating_rollback(
    quantized_weights, batch, prefix, length
):
    mx.random.seed(73)
    target = dflash_target("ricursive-dflash2")
    model = target.language_model
    if quantized_weights:
        # Exercise the fused affine kernel as well as native batch fallback.
        model = type(model)(
            replace(model.config, hidden_size=512, intermediate_size=1024, head_dim=128)
        )
        model.set_dtype(mx.bfloat16)
        nn.quantize(model, group_size=64, bits=4)
        model.eval()
    caches = [
        model.make_cache() if batch == 1 else _make_cache(model, [0] * batch)
        for _ in range(2)
    ]
    prompt = mx.random.randint(0, 128, (batch, prefix))
    if prefix:
        for cache in caches:
            mx.eval(model(prompt, cache=cache).logits)
    for accepted in (0, length // 2, length - 1):
        block = mx.random.randint(0, 128, (batch, length))
        serial_cache = deepcopy(caches[0])
        serial = [
            model(
                block[:, index : index + 1],
                cache=serial_cache,
                capture_layer_ids=[0, 2, 4],
            )
            for index in range(length)
        ]
        actual = model(
            block, cache=caches[1], capture_layer_ids=[0, 2, 4], speculative_verify=True
        )
        equal(actual.logits, mx.concatenate([part.logits for part in serial], axis=1))
        equal(
            actual.hidden_states,
            [
                mx.concatenate(parts, axis=1)
                for parts in zip(*(part.hidden_states for part in serial))
            ],
        )
        model.rollback_speculative_cache(caches[1], actual.gdn_states, accepted, length)
        assert not actual.gdn_states.active
        for index in range(accepted + 1):
            mx.eval(model(block[:, index : index + 1], cache=caches[0]).logits)
        probe = mx.random.randint(0, 128, (batch, 1))
        equal(
            model(probe, cache=caches[0]).logits, model(probe, cache=caches[1]).logits
        )
        for reference, restored in zip(*caches):
            equal(mx.array(reference.offset), mx.array(restored.offset))
        aborted = model(
            block, cache=caches[1], capture_layer_ids=[0, 2, 4], speculative_verify=True
        )
        mx.eval(aborted.logits)
        aborted.gdn_states.abort()
        equal(
            model(probe, cache=caches[0]).logits, model(probe, cache=caches[1]).logits
        )


@parametrize("family", ["dflash2", "ricursive-dflash2", "glimmer-dflash2"])
@parametrize("batch", [1, 2, 4, 8])
def test_dflash2_batched_drafting_keeps_independent_caches(family, batch):
    mx.random.seed(103)
    target, draft = dflash_target(family), dflash_drafter(family)
    target.language_model.set_dtype(mx.float32)
    draft.set_dtype(mx.float32)
    draft.bind(target)
    draft.eval()
    for layer in draft.layers:
        for conv in (layer.attention_conv, layer.mlp_conv):
            conv.base_kernel = mx.random.normal(conv.base_kernel.shape) * 0.05
    serial_caches = [draft.make_cache() for _ in range(batch)]
    batch_caches = [draft.make_cache() for _ in range(batch)]
    width = draft.config.hidden_size * len(draft.config.target_layer_ids)
    for step in range(3):
        hidden = [
            mx.random.normal((1, (11 - row) if step == 0 else row + 1, width))
            for row in range(batch)
        ]
        anchors = list(range(1 + step, batch + 1 + step))
        expected = mx.concatenate(
            [
                draft.draft_block(anchor, h, cache, 3, greedy)
                for anchor, h, cache in zip(anchors, hidden, serial_caches)
            ]
        )
        actual = draft.draft_batch(anchors, hidden, batch_caches, 3, greedy, mx.int32)
        equal(actual, expected)
        for actual_row, expected_row in zip(batch_caches, serial_caches):
            for actual_cache, expected_cache in zip(actual_row, expected_row):
                assert actual_cache.offset == expected_cache.offset
                equal(actual_cache.state, expected_cache.state, atol=2e-5, rtol=2e-5)


def test_glimmer_dflash2_window_matches_full_context_projection():
    mx.random.seed(104)
    draft = dflash_drafter("glimmer-dflash2")
    draft.bind(dflash_target("glimmer-dflash2"))
    width = draft.config.hidden_size * len(draft.config.target_layer_ids)
    hidden = mx.random.normal((1, 31, width))
    reference, windowed = draft.make_cache(), draft.make_cache()
    # The unmodified attention layers trim the context after projection.
    inputs = mx.array([[1, draft.config.mask_token_id, draft.config.mask_token_id]])
    draft._hidden(inputs, hidden, reference)
    draft.draft_block(1, hidden, windowed, 3, greedy)
    for actual, expected in zip(windowed, reference):
        assert actual.offset == expected.offset == hidden.shape[1]
        equal(actual.state, expected.state, atol=2e-5, rtol=2e-5)


def test_glimmer_acceptance_requires_per_row_caches():
    model = dflash_target("glimmer-dflash2").language_model
    uniform = module("speculative.common")._requires_uniform_batch_acceptance
    draft = dflash_drafter("glimmer-dflash2")
    batch = _make_cache(model, [0, 3])
    assert not uniform(draft, model, batch)
    assert uniform(draft, model, model.make_cache())
    batch[model.model.full_attention_idx] = module("models.cache").BatchKVCache([0, 3])
    assert uniform(draft, model, batch)


def test_glimmer_nvfp4_batch_block_ceiling(monkeypatch):
    draft = dflash_drafter("glimmer-dflash2")
    choose = module("speculative.dflash")._dflash_next_block_size
    draft.accept_lens = draft.draft_lens = [2] * 8
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    assert choose(draft, 5, 128, batch_size=8) == 5
    draft.lm_head = NS(mode="nvfp4")
    assert choose(draft, 5, 128, batch_size=8) == 4
    assert choose(draft, 5, 128, batch_size=4) == 5
    assert choose(draft, 5, 2, batch_size=8) == 2


def test_glimmer_short_single_verification_preserves_attention(monkeypatch):
    glimmer = module("models.muse_glimmer.language")
    args = glimmer.TextConfig(
        **values(
            "glimmer",
            num_attention_heads=16,
            num_key_value_heads=1,
            head_dim=128,
            layer_types=["sliding_attention", "full_attention"],
            layer_rope_theta=[10000.0, 0],
        )
    )
    attention = glimmer.Attention(args, 1)
    attention.set_dtype(mx.bfloat16)
    x = mx.random.normal((1, 4, args.hidden_size)).astype(mx.bfloat16)
    grouped = Mock(wraps=glimmer._verify_attention)
    monkeypatch.setattr(glimmer, "_verify_attention", grouped)
    expected = attention(x, mask="causal")
    actual = attention(x, mask="causal", verify_block=True)
    assert mx.array_equal(actual, expected).item()
    grouped.assert_not_called()


@parametrize("prefix,length", [(19, 3), (2048, 5), (8192, 4), (8192, 5)])
def test_glimmer_verify_attention_preserves_per_row_masks(prefix, length):
    glimmer = module("models.muse_glimmer.language")
    mx.random.seed(123)
    q = mx.random.normal((2, 32, length, 128))
    k, v = mx.random.normal((2, 2, 2, prefix + length, 128))
    scale = 128**-0.5
    mask = glimmer.create_causal_mask(
        length, offset=prefix, left_padding=mx.array([0, 5])
    )
    for m in (mask, "causal"):
        actual = glimmer._verify_attention(q, k, v, scale, m)
        expected = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=m)
        equal(actual, expected, atol=3e-5, rtol=3e-5)


@parametrize("prefix,padding", [(0, 0), (3, 0), (3, 2), (9, 0), (9, 2)])
@parametrize("family", ["ricursive-dflash2", "glimmer-dflash2"])
def test_ragged_verification_matches_independent_requests(prefix, padding, family):
    mx.random.seed(127)
    model = dflash_target(family).language_model
    model.set_dtype(mx.float32)
    capture = [0, 2, 4] if family == "ricursive-dflash2" else [0, 1]

    def visible_state(entry):
        # A block append can temporarily retain extra, masked window entries.
        if family == "glimmer-dflash2" and hasattr(entry, "max_size"):
            return tuple(x[..., -entry.max_size :, :] for x in entry.state)
        return entry.state

    cache = _make_cache(model, [0, padding])
    if prefix:
        mx.eval(model(mx.random.randint(1, 30, (2, prefix)), cache=cache).logits)
    references = [deepcopy(cache) for _ in range(2)]
    for i, row in enumerate(references):
        for entry in row:
            entry.filter(mx.array([i], mx.int32))
    for accepted in ([1, 3], [4, 2], [2, 4]):
        ids = mx.random.randint(1, 30, (2, 4))
        expected = []
        for i, row in enumerate(references):
            temporary = deepcopy(row)
            outputs = [
                model(ids[i : i + 1, t : t + 1], cache=temporary).logits
                for t in range(4)
            ]
            expected.append(mx.concatenate(outputs, axis=1))
        actual = model(
            ids, cache=cache, capture_layer_ids=capture, speculative_verify=True
        )
        equal(actual.logits, mx.concatenate(expected), atol=3e-5, rtol=3e-5)
        actual.gdn_states.commit(accepted)
        for i, (row, count) in enumerate(zip(references, accepted)):
            for t in range(count):
                mx.eval(model(ids[i : i + 1, t : t + 1], cache=row).logits)
            for a, e in zip(cache, row):
                a, e = a.extract(i), e.extract(0)
                assert a.offset == e.offset
                equal(visible_state(a), visible_state(e), atol=3e-5, rtol=3e-5)


@parametrize("window", [None, 8])
def test_ricursive_cache_batch_lifecycle(window):
    arch = module("models.ricursive.cache")

    def single():
        return arch.KVCache() if window is None else arch.RotatingKVCache(window)

    def content(cache):
        if window is None:
            return cache.state
        return tuple(
            cache._temporal_order(getattr(cache, name))[..., -window:, :]
            for name in ("keys", "values")
        )

    original = single()
    k = mx.arange(20, dtype=mx.float32).reshape(1, 1, 5, 4)
    original.update_and_fetch(k, k * 2)
    warm = original.to_batch([3])
    equal(content(warm.extract(0)), content(original))
    with pytest.raises(ValueError):
        original.to_batch([0, 0])
    batch = original.prefix_cache_merge([original, original], [5, 5])
    transaction = start_speculative_cache([batch], 4)
    for t in range(4):
        block = mx.full((2, 1, 1, 4), t + 20, mx.float32)
        batch.update_and_fetch(block, block * 2)
    transaction.commit([1, 3])
    references = [batch.extract(i) for i in range(2)] + [original]
    batch = type(batch).from_state(batch.state, batch.meta_state)
    batch.extend(warm)
    batch.filter(mx.array([2, 0, 1], mx.int32))
    for i, reference in enumerate([references[j] for j in [2, 0, 1]]):
        equal(content(batch.extract(i)), content(reference))
    batch.prepare(lengths=[1, 2, 3], right_padding=[2, 1, 0])
    block = mx.full((3, 1, 3, 4), 42, mx.float32)
    batch.update_and_fetch(block, block * 2)
    batch.finalize()
    for i, (reference, n) in enumerate(
        zip([references[j] for j in [2, 0, 1]], [1, 2, 3])
    ):
        reference.update_and_fetch(block[i : i + 1, :, :n], block[i : i + 1, :, :n] * 2)
        assert batch.extract(i).offset == reference.offset
        equal(content(batch.extract(i)), content(reference))

    empty = single().to_batch([0, 1])
    restored = type(empty).from_state(empty.state, empty.meta_state)
    restored.update_and_fetch(block[:2], block[:2])
    equal(restored.offset, mx.array([3, 2]))


@parametrize("dtype", [mx.bfloat16, mx.float16])
@parametrize("bits", [2, 4, 8])
@parametrize("batch,length", [(2, 3), (4, 5), (8, 8)])
def test_native_affine_batch_projection(dtype, bits, batch, length):
    from mlx_vlm.models.quantized import native_affine_batch_linear

    mx.random.seed(131)
    for group_size, outputs in [(32, 67), (64, 1024), (128, 256)]:
        layer = nn.Linear(512, outputs, bias=True)
        layer.set_dtype(dtype)
        layer = layer.to_quantized(group_size=group_size, bits=bits)
        layer.eval()
        inputs = mx.random.normal((batch, length, 512)).astype(dtype)
        actual = native_affine_batch_linear(layer, inputs)
        if actual is None:
            pytest.skip("Native affine batch QMV is unavailable on this device")
        expected = mx.concatenate(
            [layer(mx.contiguous(inputs[:, t : t + 1])) for t in range(length)], axis=1
        )
        equal(actual, expected)


@parametrize(
    "dtype,kind",
    [(dtype, "dense") for dtype in (mx.bfloat16, mx.float16)]
    + list(
        product(
            (mx.bfloat16, mx.float16, mx.float32),
            ("weight_scale_2", "weight_global_scale"),
        )
    ),
)
@parametrize("batch,length", [(1, 3), (2, 4), (4, 5), (8, 8)])
def test_native_block_projection(dtype, batch, length, kind):
    from mlx_vlm.models.linear import native_block_linear

    mx.random.seed(1337)
    for inputs, outputs in [(1024, 67), (1024, 2048), (4096, 512)]:
        layer = nn.Linear(inputs, outputs, bias=kind != "dense")
        layer.weight = mx.random.normal(layer.weight.shape)
        layer.set_dtype(dtype)
        if kind != "dense":
            layer = ScaledQuantizedLinear(
                layer.to_quantized(group_size=16, bits=4, mode="nvfp4"),
                mx.array(0.027 if kind == "weight_scale_2" else 37.0),
                kind,
                pre_quant_scale=mx.random.uniform(0.5, 1.5, (inputs,)),
            )
        layer.eval()
        x = mx.random.normal((batch, length, inputs)).astype(dtype)
        actual = native_block_linear(layer, x)
        if actual is None:
            pytest.skip("Native block projection is unavailable on this device")
        expected = mx.concatenate(
            [layer(mx.contiguous(x[:, t : t + 1])) for t in range(length)], axis=1
        )
        equal(actual, expected)
        equal(native_batch_linear(layer, x), expected)


@parametrize(
    "family,failure",
    [
        ("qwen", False),
        ("glm", False),
        ("deepseek", False),
        ("ling", False),
        ("glm", True),
    ],
)
def test_mtp_generation(family, failure, monkeypatch):
    mx.random.seed(2127)
    model, config = language(family, inference=True)
    drafter = mtp_drafter(family, config)
    model.eval()
    drafter.eval()
    prompt = mx.array([[1, 2, 3]])
    ordinary, speculative = model.make_cache(), model.make_cache()
    expected, inputs = [], prompt
    for _ in range(8):
        token = greedy(model(inputs, cache=ordinary).logits[:, -1])
        expected.append(token.item())
        inputs = token[:, None]
    out = model(prompt, cache=speculative, return_hidden=True, return_shared_kv=True)
    first = greedy(out.logits[:, -1]).item()
    if failure:

        def fail(*args, **kwargs):
            assert drafter._round_appended == 2 and drafter._round_transaction.active
            raise RuntimeError("injected target failure")

        monkeypatch.setattr(module("speculative.mtp"), "_mtp_verify_target", fail)
    rounds = mtp._mtp_rounds(
        model,
        drafter,
        speculative,
        out.hidden_states[-1],
        {},
        prompt_tokens=prompt,
        first_bonus=first,
        max_tokens=8,
        sampler=greedy,
        draft_block_size=4,
        greedy_sampling=True,
    )
    if failure:
        with pytest.raises(RuntimeError, match="injected target failure"):
            next(rounds)
        assert drafter._round_transaction is None and drafter._next_position == 3
        assert (
            drafter._seed_token is not None and not drafter._cache[0][2].is_speculating
        )
        assert module("speculative.mtp")._mtp_cache_offset_max(speculative) == 3
        return
    actual = [first] + [token for token, _ in rounds]
    assert actual == expected
    assert drafter._round_appended == 0


@parametrize(
    "family,length",
    [("qwen", 4), ("glm", 4), ("deepseek", 4), ("ling", 4), ("ling", 9)],
)
@parametrize("batch", [1, 2, 4])
@parametrize("dtype", [mx.float32, mx.bfloat16])
@parametrize("quantized", [False, True])
def test_verify_commit_matches_decode(family, batch, dtype, quantized, length):
    mx.random.seed(2127)
    model, _ = language(family, inference=True)
    model.load_weights(
        [
            (key, value.astype(dtype) if model.cast_predicate(key) else value)
            for key, value in tree_flatten(model.parameters())
        ]
    )
    if quantized:
        predicate = getattr(model, "quant_predicate", None) or (
            lambda path, module: True
        )
        nn.quantize(
            model,
            bits=4,
            group_size=32,
            class_predicate=lambda path, module: (
                hasattr(module, "to_quantized")
                and module.weight.shape[-1] % 32 == 0
                and predicate(path, module)
            ),
        )
    model.eval()
    reference, actual = [_make_cache(model, [0] * batch) for _ in range(2)]
    prefix = mx.broadcast_to((mx.arange(19)[None] % 30) + 1, (batch, 19))
    for cache in (reference, actual):
        mx.eval(model(prefix, cache=cache).logits)

    def verify(tokens, cache):
        result = _mtp_verify_target(
            model, tokens, cache, None, sample_target_tokens=False
        )
        return (
            result.hidden,
            mtp._mtp_logits_from_hidden(model, result.hidden),
            result.rollback_state,
        )

    def compare(actual, expected):
        # Float32 recurrent reductions allow rounding; emitted tokens remain exact.
        if family == "qwen" and dtype == mx.float32:
            assert mx.allclose(actual, expected, atol=1e-6, rtol=1e-6).item()
        else:
            assert mx.array_equal(actual, expected).item()

    # Each model owns its verifier; compare blocks with one-token verifier calls.
    for retained in (1, length, length - 1):
        tokens = mx.broadcast_to(mx.arange(4, 4 + length)[None], (batch, length))
        oracle = deepcopy(reference)
        accepted = None
        hidden_steps, logit_steps = [], []
        for i in range(length):
            hidden, logits, transaction = verify(tokens[:, i : i + 1], oracle)
            hidden_steps.append(hidden)
            logit_steps.append(logits)
            transaction.commit([1] * batch)
            if i + 1 == retained:
                accepted = deepcopy(oracle)
        hidden, logits, transaction = verify(tokens, actual)
        compare(hidden, mx.concatenate(hidden_steps, 1))
        compare(logits, mx.concatenate(logit_steps, 1))
        equal(greedy(logits), greedy(mx.concatenate(logit_steps, 1)))
        transaction.commit([retained] * batch)
        # Reuse the independent one-token oracle at the accepted prefix.
        # Replaying that prefix again would perform the same verifier calls.
        reference = accepted
        probe = mx.full((batch, 1), 20)
        compare(model(probe, cache=reference).logits, model(probe, cache=actual).logits)


def formats(groups=(64,)):
    return [
        ("affine", bits, size) for size in groups for bits in (2, 3, 4, 5, 6, 8)
    ] + [("mxfp4", 4, 32), ("mxfp8", 8, 32), ("nvfp4", 4, 16)]


def bf16_parameters(linear):
    linear.scales = linear.scales.astype(mx.bfloat16)
    if linear.biases is not None:
        linear.biases = linear.biases.astype(mx.bfloat16)
    return linear


@parametrize("mode,bits,size", formats())
@parametrize("batch", [1, 2, 4, 5, 8, 9, 16, 32, 64, 127])
def test_quantized_linear_and_argmax(mode, bits, size, batch):
    mx.random.seed(100 + bits + batch)
    dense = nn.Linear(512, 16, bias=False)
    dense.weight = dense.weight.astype(mx.bfloat16)
    linear = nn.QuantizedLinear.from_linear(
        dense, mode=mode, bits=bits, group_size=size
    )
    inputs = mx.random.normal((batch, 3, 512)).astype(mx.bfloat16)
    native = mx.concatenate(
        [linear(mx.contiguous(inputs[:, i : i + 1])) for i in range(3)], 1
    )
    expected = (
        verifier_linear._target_verify_singletons(linear, inputs)
        if mode == "nvfp4"
        else native
    )
    actual = quantized.decode_quantized_linear(linear, inputs)
    equal(native_batch_linear(linear, inputs), native)
    equal(actual, expected)
    equal(quantized.decode_quantized_argmax(linear, inputs), greedy(expected))
    allowed = mx.arange(batch * 3, dtype=mx.int32).reshape(batch, 3) % 16
    mask = (mx.array(1, dtype=mx.int32) << allowed).reshape(-1, 1)
    equal(quantized.decode_quantized_argmax(linear, inputs, token_mask=mask), allowed)


def test_qwen4_cached_decode_captures_with_quantized_head():
    mx.random.seed(2430)
    arch = module("models.qwen4_exp")
    values = model_case("qwen4_exp")["config"]
    values["text_config"].update(hidden_size=512, tie_word_embeddings=False)
    config = build_config(arch, values)
    model = arch.LanguageModel(config.text_config, config)
    model.lm_head.set_dtype(mx.bfloat16)
    model.lm_head = nn.QuantizedLinear.from_linear(model.lm_head, bits=6, group_size=64)
    assert model._supports_batch_invariant_decode()

    cache = model.make_cache()
    model(mx.array([[1, 2]]), cache=cache)
    token = mx.array([[3]])
    position = mx.full((3, 1, 1), 2)
    expected = []
    final = model.model(
        token,
        cache=deepcopy(cache),
        position_ids=position,
        capture_layer_ids=[0, 1],
        hidden_sink=expected,
    )
    for return_hidden in (False, True):
        output = model(
            token,
            cache=deepcopy(cache),
            position_ids=position,
            capture_layer_ids=[0, 1],
            return_hidden=return_hidden,
        )
        equal(output.hidden_states, [*expected, final] if return_hidden else expected)

    # Native MTP requests just the final state before the hyper-connection mixer.
    output = model(token, cache=cache, position_ids=position, return_hidden=True)
    (hidden,) = output.hidden_states
    assert hidden.shape == (
        1,
        1,
        config.text_config.hc_count * config.text_config.hidden_size,
    )


@parametrize("bits", [2, 3, 4, 5, 6, 8])
@parametrize("size", [32, 64, 128])
@parametrize("dtype", [mx.bfloat16, mx.float16])
def test_optimized_affine_rows_match_decode(bits, size, dtype):
    mx.random.seed(700 + bits + size)
    dense = nn.Linear(1024, 48, bias=False)
    dense.weight = dense.weight.astype(dtype)
    linear = nn.QuantizedLinear.from_linear(dense, bits=bits, group_size=size)
    assert quantized.supports_optimized_affine_head(linear)
    metal = mx.metal.is_available() and mx.default_device() == mx.gpu
    for length in (1, 2, 3, 4, 5, 6, 8):
        inputs = mx.random.normal((2, length, 1024)).astype(dtype)
        expected = verifier_linear._target_verify_singletons(linear, inputs)
        use_kernel = metal and (bits in (4, 5, 8) or length <= 4)
        output = quantized.optimized_affine_linear(linear, inputs)
        tokens = quantized.optimized_affine_argmax(linear, inputs)
        assert (output is not None) == use_kernel
        assert (tokens is not None) == use_kernel
        if not use_kernel:
            output = verifier_linear._target_verify_quantized_linear(linear, inputs)
            tokens = verifier_linear._target_verify_quantized_argmax(linear, inputs)
        equal(output, expected)
        equal(tokens, greedy(expected))


@parametrize("mode,bits,size", [("affine", 4, 64), ("affine", 5, 64), ("mxfp8", 8, 32)])
@parametrize("sharding", ["all-to-sharded", "sharded-to-all"])
@parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@parametrize("batch,width", [(1, 512), (2, 512), (1, 128)])
def test_sharded_block_projection(
    mode, bits, size, sharding, dtype, batch, width, monkeypatch
):
    from mlx.nn.layers.distributed import shard_linear

    mx.random.seed(2130)
    dense = nn.Linear(width, 32, bias=True)
    dense.load_weights(
        [(k, v.astype(dtype)) for k, v in tree_flatten(dense.parameters())]
    )
    layer = shard_linear(
        nn.QuantizedLinear.from_linear(dense, mode=mode, bits=bits, group_size=size),
        sharding,
    )
    layer.eval()
    inputs = mx.random.normal((batch, 8, width)).astype(dtype)[:, ::2]
    expected = mx.concatenate(
        [layer(mx.contiguous(inputs[:, i : i + 1])) for i in range(4)], axis=1
    )
    mx.eval(expected)
    if (
        sharding == "all-to-sharded"
        and batch == 1
        and width == 512
        and dtype != mx.float32
    ):
        # Column shards must enter the shared block kernel, not a per-token loop.
        def fail(*args, **kwargs):
            raise AssertionError("tokenwise fallback")

        monkeypatch.setattr(type(layer), "__call__", fail)
    equal(native_batch_linear(layer, inputs), expected)


@parametrize("mode,bits,size", formats((32, 64, 128)))
@parametrize("batch", [1, 4, 8, 64, 127])
def test_quantized_moe_hyperconnection(mode, bits, size, batch, monkeypatch):
    mx.random.seed(600 + bits + batch)
    linear = QuantizedSwitchLinear(512, 16, 4, False, size, bits, mode=mode)
    if mode == "affine":
        bf16_parameters(linear)
    inputs = mx.random.normal((batch, 2, 2, 512)).astype(mx.bfloat16)
    indices = mx.arange(batch * 4, dtype=mx.int32).reshape(batch, 2, 2) % 4
    weights = mx.softmax(mx.random.normal((batch, 2, 2)), axis=-1)
    shared = mx.random.normal((batch, 2, 16)).astype(mx.bfloat16)
    residual = mx.random.normal((batch, 2, 4, 16)).astype(mx.bfloat16)
    post, comb = mx.random.normal((batch, 2, 4)), mx.random.normal((batch, 2, 4, 4))
    routed = quantized.exact_quantized_selected_linear(linear, inputs, indices)
    expected = fast_ops.exact_hc_expand(
        SwitchGLU._combine(routed, weights, shared), residual, post, comb
    )

    def fail(*args, **kwargs):
        raise AssertionError("supported formats must use the fused backend")

    monkeypatch.setattr(
        "mlx_vlm.models.quantized_verifier.exact_quantized_selected_linear", fail
    )
    actual = quantized.exact_quantized_moe_hc_expand(
        linear, inputs, indices, weights, shared, residual, post, comb
    )
    equal(actual, expected)


@parametrize("bits", [2, 3, 4, 5, 6, 8])
@parametrize("widths", [(16, 24), (16, 24, 32), (8, 16, 24, 32)])
@parametrize("length", [2, 3, 4, 5, 6, 8])
def test_fused_projection_parity(bits, widths, length):
    mx.random.seed(51 + bits + len(widths) + length)
    linears = [
        bf16_parameters(
            nn.QuantizedLinear(512, width, bias=False, group_size=64, bits=bits)
        )
        for width in widths
    ]
    inputs = mx.random.normal((1, length, 512)).astype(mx.bfloat16)
    expected = [
        verifier_linear._target_verify_timewise(linear, inputs) for linear in linears
    ]
    metal = mx.metal.is_available() and mx.default_device() == mx.gpu
    fused = quantized.optimized_affine_linears(linears, inputs)
    assert (fused is not None) == (metal and (bits in (4, 5, 8) or length <= 4))
    actual = verifier_linear._target_verify_linears(linears, inputs)
    equal(actual, expected)


@parametrize("bits", [4, 5])
@parametrize("dtype", [mx.bfloat16, mx.float16])
@parametrize("projection", ["gate_up", "down"])
def test_affine_switch_projection_parity(bits, dtype, projection):
    mx.random.seed(2527)
    linears = [QuantizedSwitchLinear(512, 32, 4, False, 64, bits) for _ in range(2)]
    for linear in linears:
        linear.scales = linear.scales.astype(dtype)
        linear.biases = linear.biases.astype(dtype)
    indices = mx.arange(6, dtype=mx.int32).reshape(1, 3, 2) % 4
    if projection == "gate_up":
        inputs = mx.random.normal((1, 3, 512)).astype(dtype)
        expected = [
            quantized.exact_quantized_switch_linear(linear, inputs, indices)
            for linear in linears
        ]
        actual = fast_ops.exact_affine_switch_gate_up(
            NS(up_proj=linears[0], gate_proj=linears[1]), inputs, indices
        )
    else:
        inputs = mx.random.normal((1, 3, 2, 512)).astype(dtype)
        weights = mx.softmax(mx.random.normal((1, 3, 2)), axis=-1)
        shared = mx.random.normal((1, 3, 32)).astype(dtype)
        routed = quantized.exact_quantized_selected_linear(linears[0], inputs, indices)
        expected = SwitchGLU._combine(routed, weights, shared)
        actual = fast_ops.exact_affine_moe_down(
            linears[0], inputs, indices, weights, shared
        )
    assert actual is not None
    equal(actual, expected)


@parametrize("width,intermediate", [(512, 64), (4096, 640)])
@parametrize("batch", [1, 4])
@parametrize("length", [2, 4])
@parametrize("dtype", [mx.bfloat16, mx.float16])
def test_switch_glu_block_matches_decode(width, intermediate, batch, length, dtype):
    mx.random.seed(2527)
    mlp = SwitchGLU(width, intermediate, 8)
    mlp.set_dtype(dtype)
    nn.quantize(mlp, bits=4, group_size=64)
    mlp.eval()
    inputs = mx.random.normal((batch, length, width)).astype(dtype)
    indices = mx.broadcast_to(mx.arange(8), (batch, length, 8))
    expected = mx.concatenate(
        [
            mlp(mx.contiguous(inputs[:, i : i + 1]), indices[:, i : i + 1])
            for i in range(length)
        ],
        axis=1,
    )
    equal(mlp(inputs, indices), expected)


@parametrize("bits", [4, 5, 8])
@parametrize("dtype", [mx.bfloat16, mx.float16])
@parametrize("batch", [1, 2])
def test_glm_quantized_head_parity(bits, dtype, batch):
    mx.random.seed(2527)
    head = nn.QuantizedLinear(512, 32, bias=False, group_size=64, bits=bits)
    head.scales = head.scales.astype(dtype)
    head.biases = head.biases.astype(dtype)
    inputs = mx.random.normal((batch, 3, 512)).astype(dtype)
    expected = verifier_linear._target_verify_singletons(head, inputs)
    actual = module("models.glm_moe_dsa.speculative_verifier")._quantized_head_logits(
        head, inputs
    )
    assert actual is not None
    equal(actual, expected)


@parametrize("kind", ["mtp", "dflash", "eagle3"])
@parametrize("batch", [1, 2])
@parametrize("token,failure", [(4, False), (7, False), (4, True)])
def test_round_commit_close_and_abort(kind, batch, token, failure):
    target = TransactionTarget(token)
    caches = [ArraysCache(1), BatchKVCache([0] * batch) if batch > 1 else KVCache()]
    caches[0][0] = mx.zeros((batch, 1))
    initial = mx.zeros((batch, 1, 2, 1))
    caches[1].update_and_fetch(initial, initial)

    def sample(logits):
        if failure:
            raise RuntimeError("injected sampler failure")
        return greedy(logits)

    suffix = "_batch" if batch > 1 else ""
    rounds = getattr(speculative, f"_{kind}_rounds{suffix}")
    if batch > 1:
        assert speculative.get_speculative_rounds_batch(kind) is rounds
    options = dict(
        first_bonus=1 if batch == 1 else mx.ones((batch,), dtype=mx.int32),
        max_tokens=4,
        sampler=sample,
        draft_block_size=2,
    )
    if kind == "mtp":
        options["shared_kv_states"] = {}
    generator = rounds(
        target, TransactionDrafter(), caches, mx.zeros((batch, 1, 4)), **options
    )
    error = pytest.raises(RuntimeError, match="injected sampler failure")
    with error if failure else nullcontext():
        next(generator)
    retained = 0 if failure else 2 if token == 4 else 1
    assert not target.transaction.active and not caches[0].is_speculating
    assert caches[0][0].tolist() == [[float(retained)]] * batch
    offset = caches[1].offset
    equal(mx.array(offset).reshape(-1), mx.array([2 + retained] * batch))
    generator.close()


def thinking_criteria(budget, *, enabled=True, preopened=True):
    tokenizer = NS(
        encode=lambda text, **kw: [{"<think>": 1, "\n": 2, "</think>": 3}[text]]
    )
    return ThinkingBudgetCriteria(
        tokenizer,
        budget,
        thinking_start_token="<think>",
        enable_thinking=enabled,
        prompt_preopens_thinking=preopened,
    )


def test_thinking_budget_uniform_truncation_counts_only_retained_tokens():
    criteria = [thinking_criteria(1), thinking_criteria(5)]
    assert common._apply_thinking_budget(
        [7, 7], [list(range(50, 58))] * 2, criteria, [0, 1], uniform=True
    ) == ([2, 2], [[50, 51, 2], [50, 51, 52]])
    assert criteria[1].thinking_token_count == 3
    assert criteria[1].pop_forced_token_id() is None

    # The first row's pending closing token shortens the second row again.
    assert common._apply_thinking_budget(
        [4, 4], [list(range(53, 58))] * 2, criteria, [0, 1], uniform=True
    ) == ([0, 0], [[3], [53]])
    assert not criteria[0].in_thinking
    assert criteria[1].thinking_token_count == 4
    assert criteria[1].pop_forced_token_id() is None

    # The remaining row closes only after spending its own retained budget.
    assert common._apply_thinking_budget([3], [[54, 55, 56, 57]], criteria, [1]) == (
        [2],
        [[54, 55, 2]],
    )
    assert common._apply_thinking_budget([1], [[56, 57]], criteria, [1]) == (
        [0],
        [[3]],
    )
    assert not criteria[1].in_thinking


@parametrize("kind", ["mtp", "dflash", "eagle3"])
@parametrize("batch,uniform", [(1, False), (2, False), (2, True)])
@parametrize(
    "budget,token,enabled",
    [
        (0, 4, True),
        (2, 4, True),
        (20, 4, True),
        (0, 3, True),
        (0, 2, True),
        (0, 4, False),
    ],
)
@parametrize("greedy_sampling", [True, False])
def test_thinking_budget_rounds(
    kind, batch, uniform, budget, token, enabled, greedy_sampling
):
    target = TransactionTarget(token)
    target.requires_uniform_batch_acceptance = uniform
    drafter = TransactionDrafter()
    drafter.config.block_size = 5
    caches = [ArraysCache(1), BatchKVCache([0] * batch) if batch > 1 else KVCache()]
    caches[0][0] = mx.zeros((batch, 1))
    initial = mx.zeros((batch, 1, 2, 1))
    caches[1].update_and_fetch(initial, initial)
    criteria = [
        thinking_criteria(budget + row * 3, enabled=enabled) for row in range(batch)
    ]
    expected = []
    references = []
    for row in range(batch):
        reference = thinking_criteria(budget + row * 3, enabled=enabled)
        tokens = [token]
        reference(token)
        for _ in range(11):
            forced = reference.pop_forced_token_id()
            next_token = token if forced is None else forced
            tokens.append(next_token)
            reference(next_token)
        expected.append(tokens)
        references.append(reference)

    rounds = getattr(speculative, f"_{kind}_rounds" + ("_batch" if batch > 1 else ""))
    options = dict(
        first_bonus=token if batch == 1 else mx.full((batch,), token, dtype=mx.int32),
        max_tokens=12,
        sampler=greedy,
        greedy_sampling=greedy_sampling,
        draft_block_size=5,
        thinking_budget_criteria=criteria[0] if batch == 1 else criteria,
    )
    if kind == "mtp":
        options["shared_kv_states"] = {}
    actual = [[token] for _ in range(batch)]
    iterator = rounds(target, drafter, caches, mx.zeros((batch, 1, 4)), **options)
    for tokens, _ in iterator:
        for row, value in enumerate([tokens] if batch == 1 else tokens):
            if value is not None:
                actual[row].append(value)
    assert actual == expected
    for state, reference in zip(criteria, references):
        assert state.in_thinking == reference.in_thinking
        assert state.thinking_token_count == reference.thinking_token_count


@parametrize("kind", ["mtp", "dflash", "eagle3"])
@parametrize("budget", [0, 2])
def test_thinking_budget_trims_cache_before_forced_bonus(kind, budget):
    target, drafter = TransactionTarget(4), TransactionDrafter()
    drafter.config.block_size = 5
    caches = [ArraysCache(1), KVCache()]
    caches[0][0] = mx.zeros((1, 1))
    initial = mx.zeros((1, 1, 2, 1))
    caches[1].update_and_fetch(initial, initial)
    options = dict(
        first_bonus=4,
        max_tokens=12,
        sampler=greedy,
        draft_block_size=5,
        thinking_budget_criteria=thinking_criteria(budget),
    )
    if kind == "mtp":
        options["shared_kv_states"] = {}
    iterator = getattr(speculative, f"_{kind}_rounds")(
        target, drafter, caches, mx.zeros((1, 1, 4)), **options
    )
    assert next(iterator)[0] == (2 if budget == 0 else 4)
    # The forced newline is the uncached bonus. Only the preceding tokens
    # (including the old bonus) may remain in either cache.
    assert drafter.accept_lens == [budget]
    assert caches[1].offset == 2 + budget + 1
    assert caches[0][0].item() == budget + 1
    iterator.close()


def test_thinking_budget_tracks_generated_opening_and_filtered_rows():
    states = [
        thinking_criteria(0, preopened=False),
        thinking_criteria(1, preopened=False),
    ]
    for state, token in zip(states, [4, 1]):
        state(token)
    counts, rows = common._apply_thinking_budget([3], [[4, 4, 4, 4]], states, [1])
    assert counts == [2] and rows == [[4, 4, 2]]
    assert states[0].thinking_token_count == 0
    counts, rows = common._apply_thinking_budget([2], [[4, 4, 4]], states, [1])
    assert counts == [0] and rows == [[3]]
    assert not states[1].in_thinking


@parametrize("batch", [False, True])
def test_thinking_budget_generation_matches_autoregressive(batch):
    mx.random.seed(37)
    target, drafter = dflash_target("dflash2"), dflash_drafter("dflash2")
    results = []
    for use_draft in (False, True):
        options = (
            dict(draft_model=drafter, draft_kind="dflash", draft_block_size=5)
            if use_draft
            else {}
        )
        if batch:
            processor = NS(stopping_criteria=StoppingCriteria([99]))
            generator = BatchGenerator(
                target.language_model,
                processor,
                max_tokens=16,
                greedy_sampling=True,
                **options,
            )
            try:
                prompts = [[4, 5, 6], [7, 8]]
                uids = generator.insert(
                    prompts,
                    prompt_kwargs=[
                        target.get_input_embeddings(mx.array([ids])).to_dict()
                        for ids in prompts
                    ],
                    thinking_budget_criteria=[
                        thinking_criteria(0),
                        thinking_criteria(4),
                    ],
                )
                tokens = {uid: [] for uid in uids}
                while generator.has_work:
                    _, responses = generator.next()
                    for response in responses:
                        if response.token is not None:
                            tokens[response.uid].append(response.token)
                results.append(list(tokens.values()))
            finally:
                generator.close()
        else:
            criteria = thinking_criteria(2)
            tokens = []
            for token, _ in generate_step(
                mx.array([[4, 5, 6]]),
                target,
                None,
                None,
                max_tokens=16,
                temperature=0,
                thinking_budget_criteria=criteria,
                **options,
            ):
                tokens.append(token)
                if not use_draft:
                    criteria(token)
            results.append([tokens])
    assert results[0] == results[1]
    assert all(3 in row for row in results[1])
    assert drafter.draft_lens


def test_dflash2_greedy_routes_through_candidate_selector(monkeypatch):
    # Greedy (temperature=0) drafting must still run the DFlash2 candidate
    # selector. Without an override, DFlash2 inherits DFlash's greedy shortcut,
    # which argmaxes per-position logits and silently bypasses the selector —
    # the drafter's whole mechanism — collapsing acceptance.
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import CandidateSelector

    calls = {"select": 0}
    original_select = CandidateSelector.select

    def counting_select(self, *args, **kwargs):
        calls["select"] += 1
        return original_select(self, *args, **kwargs)

    monkeypatch.setattr(CandidateSelector, "select", counting_select)

    def decode(use_draft):
        mx.random.seed(37)
        target, drafter = dflash_target("dflash2"), dflash_drafter("dflash2")
        options = (
            dict(draft_model=drafter, draft_kind="dflash", draft_block_size=5)
            if use_draft
            else {}
        )
        tokens = [
            token
            for token, _ in generate_step(
                mx.array([[4, 5, 6]]),
                target,
                None,
                None,
                max_tokens=16,
                temperature=0,
                **options,
            )
        ]
        return tokens, drafter if use_draft else None

    reference, _ = decode(use_draft=False)
    calls["select"] = 0
    drafted, drafter = decode(use_draft=True)

    assert drafter.draft_lens  # the drafter actually proposed blocks
    assert calls["select"] > 0  # greedy decoding exercised the selector
    assert drafted == reference  # speculative decoding stayed lossless


def test_acceptance_walk_and_budgets():
    drafts = mx.array([[1, 2, 3], [4, 5, 6]], dtype=mx.int32)
    for retained, budget in product(range(4), (0, 1, 4)):
        targets = mx.concatenate(
            [drafts[:, :retained], mx.full((2, 4 - retained), 9)], 1
        )
        expected = [(row[:retained] + [9])[:budget] for row in drafts.tolist()]
        assert _speculative_walk_batch(drafts, targets, [budget] * 2) == (
            [retained] * 2,
            expected,
        )
    for budgets in ([1], [1, 1, 1], [1, -1]):
        with pytest.raises(ValueError):
            _speculative_walk_batch(mx.ones((2, 1)), mx.ones((2, 2)), budgets)
    drafts = mx.array([[10, 11, 12], [20, 21, 22]])
    targets = mx.array([[10, 99, 98, 97], [20, 21, 77, 76]])
    assert common._speculative_walk_batch_uniform_acceptance(
        drafts, targets, accepted_list=[1, 2], budgets=[4, 4]
    ) == ([1, 1], [[10, 99], [20, 21]])
    assert _speculative_walk_batch(
        mx.zeros((0, 2), dtype=mx.int32), mx.zeros((0, 3), dtype=mx.int32), budgets=[]
    ) == ([], [])


def test_sampler_rng_isolation():
    logits = mx.zeros((1, 8))
    sample = lambda: mx.random.categorical(logits)
    mx.random.seed(123)
    expected = [sample(), sample()]
    mx.eval(*expected)
    mx.random.seed(123)
    drafter = NS(_seed_token=None)
    rng = common._SpeculativeSamplerRNG(drafter, enabled=True)
    actual = [sample()]
    mx.eval(*actual)
    rng.target_sampled()
    rng.draft_call(lambda: setattr(drafter, "_seed_token", sample()))
    actual.append(sample())
    mx.eval(*actual)
    equal(actual, expected)
    assert drafter._seed_token is not None
    sampler = module("server.generation")._PositionedTargetSampler(
        temperature=1.0, top_p=0.95, top_k=20, seed=7
    )
    first = sampler.sample_proposal(logits, row_ids=[0], positions=[3])
    second = sampler.sample_proposal(logits, row_ids=[0], positions=[3])
    assert first.shape == (1,) and mx.array_equal(first, second).item()


@parametrize(
    "family,quant",
    [
        ("qwen", "mxfp8"),
        ("glm", "affine"),
        ("glm", "mxfp8"),
        ("ling", "affine"),
        ("ling", "mxfp8"),
    ],
)
def test_split_and_requantize_checkpoint(tmp_path, family, quant):
    name = TINY_MODELS[family]["module"]
    text = tiny_config(family)
    text.mtp_num_hidden_layers = 1
    prefix = (
        "mtp.layers.0.mlp.down_proj"
        if family == "qwen"
        else f"model.language_model.layers.{text.num_hidden_layers}.eh_proj"
    )
    key = "layers.0.mlp.down_proj" if family == "qwen" else "eh_proj"
    if family == "ling":
        prefix = f"model.layers.{text.num_hidden_layers}.attention.q_b_proj"
        key = "mtp.attention.q_b_proj"
    fp8 = family in ("qwen", "ling") or quant == "affine"
    config = dict(model_type=name, text_config=text.to_dict())
    weights = {prefix + ".weight": mx.ones((128, 128), dtype=mx.bfloat16)}
    if fp8:
        config["quantization_config"] = dict(
            quant_method="fp8", fmt="e4m3", weight_block_size=[128, 128]
        )
        weights[prefix + ".weight"] = mx.to_fp8(weights[prefix + ".weight"])
        weights[prefix + ".weight_scale_inv"] = mx.full(
            (1, 1), 0.125, dtype=mx.bfloat16
        )
    kwargs = (
        dict(q_bits=4, q_group_size=64) if quant == "affine" else dict(q_mode="mxfp8")
    )
    result, written, _ = split_checkpoint(tmp_path, config, weights, **kwargs)
    expected = (
        dict(group_size=64, bits=4, mode="affine")
        if quant == "affine"
        else dict(group_size=32, bits=8, mode="mxfp8")
    )
    assert result["quantization"] == result["quantization_config"] == expected
    assert written[key + ".weight"].dtype == mx.uint32
    assert written[key + ".scales"].dtype == (
        mx.bfloat16 if quant == "affine" else mx.uint8
    )
    assert not any(key.endswith("weight_scale_inv") for key in written)
    assert (key + ".biases" in written) == (quant == "affine")


@parametrize(
    "family",
    [
        "dflash2",
        "ricursive-dflash2",
        "glimmer-dflash2",
        "glimmer",
        "dspark-lfm2",
        "dspark-qwen",
    ],
)
def test_checkpoint_routing_and_validation(tmp_path, family):
    settings = dflash_config(family)
    (tmp_path / "config.json").write_text(json.dumps(settings))
    assert resolve_drafter_kind(tmp_path) == "dflash"
    drafter = dflash_drafter(family)
    target = dflash_target(family)
    if family == "glimmer":
        target.language_model.config.model_type = "other"
    else:
        config = target.language_model.config
        getattr(config, "text_config", config).hidden_size += 1
    with pytest.raises(ValueError):
        validate_drafter_compatibility(target, drafter, "dflash")


@parametrize("family", ["dflash2", "dspark-qwen"])
@parametrize("nested", [False, True])
def test_standalone_drafter_with_mtp_backbone(tmp_path, family, nested):
    from mlx_vlm.speculative.drafters.mtp_split import detect_mtp_splitter

    config = dflash_config(family)
    config["model_type"] = "qwen3_5"
    if nested:
        config["text_config"] = tiny_config("qwen").to_dict()
        config["text_config"]["model_type"] = "qwen3_5"
    model_type = "dflash2" if family == "dflash2" else "dspark"
    arch = module(f"speculative.drafters.{model_type}")
    reference = arch.Model(arch.ModelConfig.from_dict(config))
    expected = dict(tree_flatten(reference.parameters()))
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), expected, metadata={"format": "mlx"}
    )

    draft, kind = load_drafter(str(tmp_path))
    assert isinstance(draft, arch.Model)
    assert kind == resolve_drafter_kind(tmp_path) == "dflash"
    assert detect_mtp_splitter(tmp_path) is None
    equal(dict(tree_flatten(draft.parameters())), expected)


def test_custom_drafter_with_mtp_backbone(tmp_path):
    from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter

    config = values(
        model_type="qwen3_5",
        model_file="model.py",
        head_dim=8,
        mask_token_id=31,
        target_layer_ids=[0],
        block_size=3,
    )
    arch = module("speculative.drafters.qwen3_dflash")
    reference = arch.Model(arch.ModelConfig.from_dict(config))
    expected = dict(tree_flatten(reference.parameters()))
    (tmp_path / "config.json").write_text(json.dumps(config))
    model_file = tmp_path / "model.py"
    model_file.write_text(
        "from mlx_vlm.speculative.drafters.qwen3_dflash import Model, ModelConfig\n"
    )
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), expected, metadata={"format": "mlx"}
    )

    draft, kind = load_drafter(str(tmp_path), trust_remote_code=True)
    assert isinstance(draft, arch.Model)
    assert kind == resolve_drafter_kind(tmp_path) == "dflash"
    assert get_mtp_splitter(source_config=config) is None
    equal(dict(tree_flatten(draft.parameters())), expected)

    model_file.unlink()
    with pytest.raises(FileNotFoundError, match="model_file"):
        load_drafter(str(tmp_path))


def split_checkpoint(
    path, config, weights, *, separate=False, indexed=False, **options
):
    (path / "config.json").write_text(json.dumps(config))
    shard = "mtp.safetensors" if separate else "model.safetensors"
    mx.save_safetensors(str(path / shard), weights)
    if separate or indexed:
        index = (
            {"model.foo": "model.safetensors"}
            if separate
            else dict.fromkeys(weights, shard)
        )
        (path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )
    output = path / "draft"
    split_mtp(str(path), str(output), **options)
    config = json.loads((output / "config.json").read_text())
    weights = {
        k: v
        for shard in sorted(output.glob("*.safetensors"))
        for k, v in mx.load(str(shard)).items()
    }
    return config, weights, output


@parametrize("family", ["qwen3_5", "qwen3_5_moe", "qwen3_next"])
@parametrize("layout", ["hf", "mlx", "affine", "fp8"])
@parametrize("indexed", [False, True])
@parametrize("config_location", ["text", "root"])
def test_load_bundled_qwen_mtp(
    tmp_path, monkeypatch, family, layout, indexed, config_location
):
    arch = module("speculative.drafters.qwen3_5_mtp")
    text = tiny_config(
        "qwen", hidden_size=128, intermediate_size=128, head_dim=16
    ).to_dict()
    text.update(model_type=family + "_text", mtp_num_hidden_layers=1)
    if family != "qwen3_5":
        text.update(
            num_experts=2,
            num_experts_per_tok=1,
            shared_expert_intermediate_size=128,
            moe_intermediate_size=128,
        )
    reference = arch.Model(arch.ModelConfig.from_dict({"text_config": text}))
    reference.set_dtype(mx.bfloat16)
    config = dict(model_type=family, text_config=text)
    if family == "qwen3_next":
        config = dict(text, model_type=family)
        rope = config.pop("rope_parameters")
        config.update(
            rope_theta=rope["rope_theta"],
            partial_rotary_factor=rope["partial_rotary_factor"],
            decoder_sparse_step=1,
            mlp_only_layers=[],
            full_attention_interval=1,
        )
        if indexed:
            config["norm_topk_prob"] = True
        next_arch = module("models.qwen3_next.language")
        reference.layers = [
            next_arch.Qwen3NextDecoderLayer(next_arch.ModelConfig.from_dict(config), 0)
        ]
        reference.set_dtype(mx.bfloat16)
    text_config = config.get("text_config") or config
    config = (
        dict(text_config, model_type=family)
        if config_location == "root"
        else dict(model_type=family, text_config=text_config)
    )
    mlx_layout = layout in ("mlx", "affine")
    if layout == "affine":
        quant = dict(group_size=32, bits=4, mode="affine")
        fc_quant = dict(group_size=32, bits=8, mode="affine")
        nn.quantize(
            reference,
            **quant,
            class_predicate=lambda path, layer: (
                fc_quant if path == "fc" else hasattr(layer, "to_quantized")
            ),
        )
        config["quantization"] = {**quant, "fc": quant, "mtp.fc": fc_quant}
    weights = {
        "mtp." + key: value if mlx_layout or value.ndim != 1 else value - 1
        for key, value in tree_flatten(reference.parameters())
    }
    if family == "qwen3_next" and not mlx_layout:
        for key in list(weights):
            if ".switch_mlp." in key:
                for expert, value in enumerate(weights.pop(key)):
                    weights[key.replace(".switch_mlp.", f".experts.{expert}.")] = value
    elif family.endswith("moe") and not mlx_layout:
        prefix = "mtp.layers.0.mlp."
        weights[prefix + "experts.gate_up_proj"] = mx.concatenate(
            [
                weights.pop(prefix + f"switch_mlp.{p}.weight")
                for p in ("gate_proj", "up_proj")
            ],
            axis=-2,
        )
        weights[prefix + "experts.down_proj"] = weights.pop(
            prefix + "switch_mlp.down_proj.weight"
        )
    if layout == "fp8":
        config["quantization_config"] = dict(
            quant_method="fp8", fmt="e4m3", weight_block_size=[128, 128]
        )
        weights["mtp.fc.weight"] = mx.to_fp8(weights["mtp.fc.weight"])
        weights["mtp.fc.weight_scale_inv"] = mx.ones((1, 2), dtype=mx.bfloat16)
        reference.fc.weight = mx.from_fp8(weights["mtp.fc.weight"], dtype=mx.bfloat16)
        reference.fc = nn.QuantizedLinear.from_linear(
            reference.fc, group_size=32, bits=8, mode="mxfp8"
        )
    elif layout == "hf":
        # The target's quantization must not quantize its bundled BF16 head.
        config["quantization_config"] = dict(
            quant_method="compressed-tensors", format="nvfp4-pack-quantized"
        )
    weights["model.unused.weight"] = mx.ones((2, 2))
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        weights,
        metadata={"format": "mlx" if mlx_layout else "pt"},
    )
    if indexed:
        weight_map = dict.fromkeys(weights, "model.safetensors")
        # A base-only shard must not be opened by the drafter loader.
        weight_map["model.unused.weight"] = "unavailable-base.safetensors"
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    with monkeypatch.context() as patcher:
        patcher.setattr(
            "mlx_vlm.utils.load_model",
            Mock(side_effect=AssertionError("must not load the target as a drafter")),
        )
        draft, kind = load_drafter(str(tmp_path), lazy=indexed)
    assert kind == "mtp" and draft.config.model_type == "qwen3_5_mtp"
    assert draft.config.block_size == 3 and len(draft.layers) == 1
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before
    inputs = mx.random.normal((1, 2, 128)).astype(mx.bfloat16)
    positions = mx.array([[0, 1]])
    actual = draft._forward_hidden(inputs, inputs, draft.make_cache(), positions)
    if family == "qwen3_next":
        hidden = reference.fc(
            mx.concatenate(
                [
                    reference.pre_fc_norm_embedding(inputs),
                    reference.pre_fc_norm_hidden(inputs),
                ],
                axis=-1,
            )
        )
        expected = reference.norm(
            reference.layers[0](hidden, mask="causal", cache=KVCache())
        )
        equal(actual, expected, atol=1e-3, rtol=1e-3)
    else:
        expected = reference._forward_hidden(
            inputs, inputs, reference.make_cache(), positions
        )
        equal(actual, expected)
    assert mx.isfinite(actual).all().item()

    output = split_mtp(str(tmp_path), str(tmp_path / "draft"))
    standalone, standalone_kind = load_drafter(str(output))
    assert standalone_kind == kind
    equal(
        dict(tree_flatten(draft.parameters())),
        dict(tree_flatten(standalone.parameters())),
    )

    if layout in ("hf", "fp8"):
        if layout == "hf":
            with pytest.raises(ValueError, match="Activation quantization requires"):
                load_drafter(str(tmp_path), quantize_activations=True)
        else:
            activated, _ = load_drafter(str(tmp_path), quantize_activations=True)
            standalone_activated, _ = load_drafter(
                str(output), quantize_activations=True
            )
            assert isinstance(activated.fc, nn.QQLinear)
            fc_inputs = mx.concatenate([inputs, inputs], axis=-1)
            equal(activated.fc(fc_inputs), standalone_activated.fc(fc_inputs))


@parametrize("missing", ["all", "most", "norm"])
def test_load_bundled_qwen_mtp_rejects_missing_weights(tmp_path, missing):
    config = dict(model_type="qwen3_5", text_config=tiny_config("qwen").to_dict())
    config["text_config"]["mtp_num_hidden_layers"] = 1
    (tmp_path / "config.json").write_text(json.dumps(config))
    if missing == "norm":
        arch = module("speculative.drafters.qwen3_5_mtp")
        model = arch.Model(arch.ModelConfig.from_dict(config))
        weights = {
            "mtp." + key: value for key, value in tree_flatten(model.parameters())
        }
        del weights["mtp.norm.weight"]
    else:
        weights = {
            "mtp.fc.weight" if missing == "most" else "model.unused": mx.ones((16, 32))
        }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    with pytest.raises(ValueError, match="Missing|missing|No MTP tensors"):
        load_drafter(str(tmp_path), kind="mtp")


@parametrize("type_key", ["model_type", "speculators_model_type"])
@parametrize("model_type", ["qwen3_5_mtp", "QWEN3_5_MTP"])
def test_bundled_qwen_mtp_kind_and_standalone_loading(tmp_path, type_key, model_type):
    from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter

    arch = module("speculative.drafters.qwen3_5_mtp")
    text = tiny_config("qwen").to_dict()
    text["model_type"] = "qwen3_5"
    config = dict(model_type="qwen3_5", text_config=text)
    reference = arch.Model(arch.ModelConfig.from_dict(config))
    weights = {
        "mtp." + k: v if v.ndim != 1 else v - 1
        for k, v in tree_flatten(reference.parameters())
    }
    _, _, output = split_checkpoint(tmp_path, config, weights)
    assert resolve_drafter_kind(tmp_path, "dflash") == "mtp"
    standalone_config_path = output / "config.json"
    standalone_config = json.loads(standalone_config_path.read_text())
    standalone_config.pop("model_type")
    standalone_config[type_key] = model_type
    standalone_config_path.write_text(json.dumps(standalone_config))

    standalone, kind = load_drafter(str(output))
    assert isinstance(standalone, arch.Model)
    assert kind == resolve_drafter_kind(output) == "mtp"
    assert get_mtp_splitter(source_config=standalone_config) is None
    expected = dict(tree_flatten(reference.parameters()))
    equal(dict(tree_flatten(standalone.parameters())), expected)


@parametrize(
    "family, model_type",
    [
        ("ling", "bailing_hybrid"),
        ("glm", "glm5_next"),
        ("glm", "glm5_next_text"),
        ("deepseek", "deepseek_v4"),
        ("hy_v4", "hy_v4"),
        ("glm_moe_dsa", "glm_moe_dsa"),
        ("qwen4_exp", "qwen4_exp"),
        ("qwen4_exp", "qwen4_exp_text"),
        ("inkling", "inkling"),
        ("inkling", "inkling_mm_model"),
    ],
)
@parametrize("config_location", ["root", "text", "root-fallback"])
def test_load_registered_native_drafter(
    tmp_path, monkeypatch, family, model_type, config_location
):
    if family in TINY_MODELS:
        text = tiny_config(family).to_dict()
        runtime = TINY_MODELS[family]["module"]
    elif family in ("hy_v4", "glm_moe_dsa"):
        text = values("mla_mtp", model_type=family)
        runtime = family
    else:
        case = next(
            c
            for c in module("tests.test_models").DATA["cases"]
            if c["module"] == family
        )
        text = deepcopy(case["config"]["text_config"])
        runtime = family
    arch = module(f"speculative.drafters.{runtime}_mtp")
    reference = arch.Model(arch.ModelConfig.from_dict({"text_config": text}))
    reference.set_dtype(mx.bfloat16)
    weights = {}
    for key, value in tree_flatten(reference.parameters()):
        if family == "ling":
            if key == "mtp.attention.unembed_out.weight":
                continue
            if key == "mtp.attention.embed_q.weight":
                value = mx.concatenate(
                    [
                        value.swapaxes(-1, -2),
                        reference.mtp.attention.unembed_out.weight,
                    ],
                    axis=1,
                ).reshape(-1, text["kv_lora_rank"])
                key = "mtp.attention.kv_b_proj.weight"
            key = f"model.layers.{text['num_hidden_layers']}." + key.removeprefix(
                "mtp."
            )
            if ".switch_mlp." in key:
                for expert, tensor in enumerate(value):
                    weights[key.replace(".switch_mlp.", f".experts.{expert}.")] = tensor
                continue
        elif family == "glm":
            key = key.removeprefix("mtp_block.")
            key = key.replace("shared_head_norm.", "shared_head.norm.")
            key = f"model.language_model.layers.{text['num_hidden_layers']}.{key}"
        elif family == "deepseek":
            key = "mtp.0." + key.removeprefix("decoder.")
            for component in ("attn", "ffn"):
                key = key.replace(f"{component}_hc.", f"hc_{component}_")
        elif family == "hy_v4":
            key = key.removeprefix("decoder.")
            if key == "norm.weight":
                key = "final_layernorm.weight"
            key = "model.mtp_layers.0." + key
        elif family == "glm_moe_dsa":
            key = key.removeprefix("mtp.").replace(
                "shared_head_norm.", "shared_head.norm."
            )
            key = f"model.layers.{text['num_hidden_layers']}.{key}"
            if ".switch_mlp." in key:
                for expert, tensor in enumerate(value):
                    weights[key.replace(".switch_mlp.", f".experts.{expert}.")] = tensor
                continue
        elif family == "qwen4_exp":
            key = "language_model.mtp." + key
        elif family == "inkling":
            if key == "norm.weight":
                weights["model.llm.norm.weight"] = value
                continue
            key = "model.mtp." + key.replace("blocks.", "layers.")
            if ".qkvr_proj.weight" in key:
                sizes = reference.blocks[0].transformer_block.self_attn.qkvr_dims
                for name, tensor in zip(
                    ("wq_du", "wk_dv", "wv_dv", "wr_du"),
                    mx.split(value, np.cumsum(sizes[:-1]).tolist()),
                ):
                    weights[key.replace("self_attn.qkvr_proj", f"attn.{name}")] = tensor
                continue
            key = key.replace("self_attn.o_proj", "attn.wo_ud")
            key = key.replace("self_attn.rel_proj", "attn.rel_logits_proj.weight")
            key = key.replace("self_attn.", "attn.")
            key = key.replace("input_layernorm", "attn_norm").replace(
                "post_attention_layernorm", "mlp_norm"
            )
            if ".conv.weight" in key:
                key = key.replace(".conv.weight", ".weight")
                value = value.transpose(0, 2, 1)
        weights[key] = value
    config = dict(model_type=model_type, text_config=text)
    if config_location == "root":
        config = dict(text, model_type=model_type)
    elif config_location == "text":
        config["model_type"] = "multimodal_wrapper"
        text["model_type"] = model_type
    elif config_location == "root-fallback":
        text["model_type"] = "unregistered_text_type"
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "mtp.safetensors"), weights)
    weight_map = dict.fromkeys(weights, "mtp.safetensors")
    weight_map["model.unused.weight"] = "unavailable-base.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    with monkeypatch.context() as patcher:
        patcher.setattr(
            "mlx_vlm.utils.load_model",
            Mock(side_effect=AssertionError("must not load the target as a drafter")),
        )
        draft, kind = load_drafter(str(tmp_path), kind="dflash")
    assert kind == "mtp" and isinstance(draft, arch.Model)
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before
    expected = dict(tree_flatten(reference.parameters()))
    actual = dict(tree_flatten(draft.parameters()))
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        equal(value, expected[key])

    from mlx_vlm.speculative.drafters.mtp_split import detect_mtp_splitter

    assert detect_mtp_splitter(tmp_path).output_model_type == draft.config.model_type
    output = split_mtp(str(tmp_path), str(tmp_path / "draft"))
    standalone, standalone_kind = load_drafter(str(output))
    assert standalone_kind == kind
    equal(actual, dict(tree_flatten(standalone.parameters())))


@parametrize("model_type", ["qwen4_moe", "qwen4_moe_text"])
@parametrize(
    "gate",
    [{}, {"output_gate_type": None}, {"output_gate_type": "sigmoid"}],
    ids=["missing-gate", "null-gate", "explicit-gate"],
)
def test_qwen4_moe_mtp_config_roundtrip(tmp_path, model_type, gate):
    config = deepcopy(model_case(model_type)["config"])
    text = config.get("text_config", config)
    if model_type == "qwen4_moe":
        # The target can infer the nested text type from its wrapper.
        del text["model_type"]
    del text["output_gate_type"]
    text.update(gate)
    text["rope_parameters"] = {"rope_type": "default", "rope_theta": 20000}
    target_arch, _ = get_model_and_args(config)
    target = target_arch.Model(target_arch.ModelConfig.from_dict(config))
    expected = target.language_model.args
    draft_arch = module("speculative.drafters.qwen4_exp_mtp")
    reference = draft_arch.Model(draft_arch.ModelConfig(text_config=expected))
    weights = dict(tree_flatten(reference.parameters()))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        {"mtp." + key: value for key, value in weights.items()},
    )
    (tmp_path / "config.json").write_text(json.dumps(config))

    output = split_mtp(str(tmp_path), str(tmp_path / "draft"))
    config_path = output / "config.json"
    saved = json.loads(config_path.read_text())
    assert saved["text_config"]["output_gate_type"] == expected.output_gate_type
    assert saved["text_config"]["rope_parameters"] == expected.rope_parameters
    assert saved["text_config"]["model_type"] == expected.model_type
    for path in (tmp_path, output):
        draft, kind = load_drafter(str(path))
        assert kind == "mtp"
        validate_drafter_compatibility(target, draft, kind)
        assert draft.args.to_dict() == expected.to_dict()
        equal(dict(tree_flatten(draft.parameters())), weights)

    # Previously extracted heads can contain the unnormalized source config.
    saved["text_config"] = dict(text, model_type=expected.model_type)
    config_path.write_text(json.dumps(saved))
    draft, _ = load_drafter(str(output))
    assert draft.args.to_dict() == expected.to_dict()


@parametrize("prefix", ["mtp.", "language_model.mtp.", "model.mtp."])
@parametrize("quantize_down", [True, False])
def test_load_bundled_qwen4_exp_mtp_per_layer_quantization(
    tmp_path, prefix, quantize_down
):
    text = deepcopy(model_case("qwen4_exp")["config"]["text_config"])
    text.update(
        hidden_size=128,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=64,
        head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        indexer_head_dim=32,
    )
    arch = module("speculative.drafters.qwen4_exp_mtp")
    reference = arch.Model(arch.ModelConfig.from_dict({"text_config": text}))
    reference.set_dtype(mx.bfloat16)

    base_quant = dict(group_size=64, bits=8, mode="affine")
    wide_group = dict(group_size=128, bits=8, mode="affine")
    four_bit = dict(group_size=64, bits=4, mode="affine")
    down_quant = four_bit if quantize_down else False
    switch_mlp = "layers.0.mlp.switch_mlp"
    experts = "layers.0.mlp.experts"
    overrides = {
        "layers.0.self_attn.q_proj": wide_group,
        "fc_embedding": four_bit,
        "layers.0.mlp.gate": False,
        f"{switch_mlp}.gate_proj": wide_group,
        f"{switch_mlp}.up_proj": wide_group,
        f"{switch_mlp}.down_proj": down_quant,
    }

    def predicate(path, layer):
        if (
            not hasattr(layer, "to_quantized")
            or layer.weight.shape[-1] % base_quant["group_size"] != 0
        ):
            return False
        return overrides.get(path, True)

    nn.quantize(reference, **base_quant, class_predicate=predicate)

    config = dict(
        model_type="qwen4_exp",
        text_config=text,
        quantization={
            **base_quant,
            # Unrelated target-model override must not interfere with MTP remap.
            "language_model.model.layers.0.self_attn.q_proj": base_quant,
            f"{prefix}layers.0.self_attn.q_proj": wide_group,
            f"{prefix}fc_embedding": four_bit,
            f"{prefix}layers.0.mlp.gate": False,
            f"{prefix}{experts}.gate_up_proj": wide_group,
            f"{prefix}{experts}.down_proj": down_quant,
        },
    )
    weights = dict(tree_flatten(reference.parameters()))
    for param in ("weight", "scales", "biases"):
        weights[f"{experts}.gate_up_proj.{param}"] = mx.concatenate(
            [
                weights.pop(f"{switch_mlp}.{proj}.{param}")
                for proj in ("gate_proj", "up_proj")
            ],
            axis=-2,
        )
        down_key = f"{switch_mlp}.down_proj.{param}"
        if down_key in weights:
            weights[f"{experts}.down_proj.{param}"] = weights.pop(down_key)
    weights = {prefix + key: value for key, value in weights.items()}
    weights["model.unused.weight"] = mx.ones((2, 2))
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), weights, metadata={"format": "mlx"}
    )

    draft, kind = load_drafter(str(tmp_path))
    assert kind == "mtp" and draft.config.model_type == "qwen4_exp_mtp"
    assert draft.layers[0].self_attn.q_proj.group_size == 128
    assert draft.layers[0].self_attn.k_proj.group_size == 64
    assert draft.fc_embedding.bits == 4
    assert draft.fc_hidden.bits == 8
    assert not isinstance(draft.layers[0].mlp.gate, nn.QuantizedLinear)
    equal(
        dict(tree_flatten(draft.parameters())),
        dict(tree_flatten(reference.parameters())),
    )

    output = split_mtp(str(tmp_path), str(tmp_path / "draft"))
    exported = json.loads((output / "config.json").read_text())["quantization"]
    assert exported["layers.0.mlp.gate"] is False
    assert exported[f"{switch_mlp}.gate_proj"] == wide_group
    assert exported[f"{switch_mlp}.up_proj"] == wide_group
    assert exported[f"{switch_mlp}.down_proj"] == down_quant
    standalone, standalone_kind = load_drafter(str(output))
    assert standalone_kind == kind
    assert standalone.layers[0].self_attn.q_proj.group_size == 128
    assert standalone.fc_embedding.bits == 4
    assert not isinstance(standalone.layers[0].mlp.gate, nn.QuantizedLinear)
    equal(
        dict(tree_flatten(draft.parameters())),
        dict(tree_flatten(standalone.parameters())),
    )


def nemotron_target_and_drafter():
    config = model_case("nemotron_super_vl")["config"]
    target = module("models.nemotron_h_nano_omni")
    draft = module("speculative.drafters.nemotron_h_mtp")
    return (
        config,
        target.Model(target.ModelConfig.from_dict(config)),
        draft.Model(draft.ModelConfig(text_config=config["llm_config"])),
    )


@parametrize("case_name", ["nemotron_super_vl", "nemotron_bolt"])
def test_hidden_state_output_preserves_speculative_flags(case_name):
    case = model_case(case_name)
    arch = module("models." + case["module"])
    model = arch.Model(build_config(arch, case["config"])).language_model
    ids = mx.array([[1, 2, 3]])
    output = model(
        ids,
        cache=model.make_cache(),
        output_hidden_states=True,
        speculative_verify=True,
        skip_logits=True,
        return_shared_kv=True,
    )
    assert output.logits is None
    assert output.shared_kv_states == {}
    assert output.gdn_states
    assert len(output.hidden_states) == len(model.layers) + 1
    equal(output.hidden_states[0], model.get_input_embeddings(ids))


@parametrize("quantized", [False, True])
def test_nemotron_native_mtp_load_split_and_forward(tmp_path, quantized):
    mx.random.seed(42)
    config, target, reference = nemotron_target_and_drafter()
    expected = dict(tree_flatten(reference.parameters()))
    source = {}
    for key, weight in expected.items():
        if ".switch_mlp." not in key:
            source["language_model.mtp." + key] = weight
            continue
        prefix, projection = key.split(".switch_mlp.")
        projection = projection.replace("fc1", "up_proj").replace("fc2", "down_proj")
        decoded = []
        for expert, value in enumerate(weight):
            path = f"language_model.mtp.{prefix}.experts.{expert}.{projection}"
            if quantized:
                scale = 0.137 * (expert + 1)
                packed, scales = mx.quantize(value / scale, mode="nvfp4")
                source[path] = packed.view(mx.uint8)
                source[path.removesuffix("weight") + "weight_scale"] = scales
                source[path.removesuffix("weight") + "weight_scale_2"] = mx.array(scale)
                source[path.removesuffix("weight") + "input_scale"] = mx.array(1.0)
                value = (
                    mx.dequantize(packed, scales, mode="nvfp4", dtype=mx.float32)
                    * scale
                )
            else:
                source[path] = value
            decoded.append(value)
        expected[key] = mx.stack(decoded)
    if quantized:
        config["quantization_config"] = {
            "quant_method": "modelopt_mixed",
            "quant_algo": "MIXED_PRECISION",
        }
        source["language_model.mtp.layers.0.mixer.k_proj.k_scale"] = mx.array(1.0)
    reference.load_weights(list(expected.items()))
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "mtp.safetensors"), source)
    weight_map = dict.fromkeys(source, "mtp.safetensors")
    # Loading the drafter must not open the much larger target shards.
    weight_map["language_model.backbone.embeddings.weight"] = "absent.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    draft, kind = load_drafter(str(tmp_path))
    assert kind == "mtp"
    ids = mx.array([[1, 2, 3]])
    hidden = target.language_model(ids, return_hidden=True).hidden_states[-1]
    reference.reset(target)
    expected_hidden, _ = reference._forward_tokens(ids, hidden, mx.int32)
    draft.reset(target)
    actual_hidden, _ = draft._forward_tokens(ids, hidden, mx.int32)
    equal(actual_hidden, expected_hidden, atol=1e-4, rtol=1e-4)
    # Cached singleton forwards must match a causal block.
    draft.reset(target)
    steps = [
        draft._forward_tokens(ids[:, i : i + 1], hidden[:, i : i + 1], mx.int32)[0]
        for i in range(ids.shape[1])
    ]
    equal(mx.concatenate(steps, axis=1), actual_hidden, atol=1e-4, rtol=1e-7)
    output = split_mtp(str(tmp_path), str(tmp_path / "draft"))
    reloaded, kind = load_drafter(str(output))
    reloaded.reset(target)
    roundtrip, _ = reloaded._forward_tokens(ids, hidden, mx.int32)
    equal(roundtrip, actual_hidden)
    source.pop("language_model.mtp.layers.0.eh_proj.weight")
    mx.save_safetensors(str(tmp_path / "mtp.safetensors"), source)
    weight_map.pop("language_model.mtp.layers.0.eh_proj.weight")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    with pytest.raises(ValueError, match="Missing"):
        load_drafter(str(tmp_path))


@parametrize("quantized", [False, True])
def test_nemotron_mtp_greedy_matches_bf16_logprob_ties(quantized):
    arch = module("models.nemotron_h.language")
    config = model_case("nemotron_super_vl")["config"]["llm_config"]
    config["hidden_size"] = 512  # Exercise the optimized affine head on Metal.
    lm = arch.LanguageModel(arch.ModelConfig.from_dict(config))
    lm.set_dtype(mx.bfloat16)
    lm.lm_head.weight = mx.zeros_like(lm.lm_head.weight)
    lm.lm_head.weight[1, 0] = 1
    if quantized:
        lm.lm_head = lm.lm_head.to_quantized(group_size=32, bits=4)
    hidden = mx.zeros((1, 2, lm.config.hidden_size), dtype=mx.bfloat16)
    hidden[0, 0, 0] = 1e-4
    hidden[0, 1, 0] = 1

    logits = lm.speculative_logits_from_hidden(hidden)
    assert mx.argmax(logits, axis=-1).tolist() == [[1, 1]]
    # Only the first position rounds to a tie in generate_step's BF16 logprobs.
    assert lm.speculative_argmax_from_hidden(hidden).tolist() == [[0, 1]]


@parametrize("media", ["text", "image", "video"])
@parametrize("dtype", [mx.float32, mx.bfloat16])
@parametrize("temperature", [0, 0.7])
def test_nemotron_mtp_generation_matches_autoregressive(
    media, dtype, temperature, monkeypatch
):
    mx.random.seed(19)
    config, model, draft = nemotron_target_and_drafter()
    model.set_dtype(dtype)
    draft.set_dtype(dtype)
    model.eval()
    draft.eval()
    prefill = Mock(wraps=draft.prefill_from_target_hidden)
    monkeypatch.setattr(draft, "prefill_from_target_hidden", prefill)
    ids = mx.array([[1, 2, 3]])
    pixels = None
    kwargs = {}
    if media == "image":
        ids = mx.array([[1, 18, 3]])
        pixels = mx.random.normal((1, 3, 32, 32))
    elif media == "video":
        ids = mx.array([[1, 18, 18, 18, 3]])
        kwargs["pixel_values_videos"] = mx.random.normal((6, 3, 32, 32))
        kwargs["video_pruning_rate"] = 0
        embeds = model.get_input_embeddings(ids, **kwargs)
        assert embeds.inputs_embeds.shape[1] == ids.shape[1]
    common = dict(
        max_tokens=12, temperature=temperature, seed=19, prefill_step_size=2, **kwargs
    )
    expected = [t for t, _ in generate_step(ids, model, pixels, None, **common)]
    actual = [
        t
        for t, _ in generate_step(
            ids,
            model,
            pixels,
            None,
            draft_model=draft,
            draft_kind="mtp",
            draft_block_size=4,
            **common,
        )
    ]
    assert actual == expected
    assert draft.draft_lens and any(
        a < d for a, d in zip(draft.accept_lens, draft.draft_lens)
    )
    prompt_ids, prompt_hidden = prefill.call_args.args[:2]
    assert prompt_ids.tolist() == ids.tolist()
    assert prompt_hidden.shape[1] == ids.shape[1]


def test_nemotron_mtp_rejects_pruned_video():
    config, model, draft = nemotron_target_and_drafter()
    with pytest.raises(ValueError, match="video_pruning_rate=0"):
        list(
            generate_step(
                mx.array([[1, 18, 18, 18, 3]]),
                model,
                None,
                None,
                pixel_values_videos=mx.zeros((6, 3, 32, 32)),
                draft_model=draft,
                draft_kind="mtp",
                max_tokens=3,
                temperature=0,
            )
        )


@parametrize("accepted", [0, 1, 3])
def test_nemotron_mtp_mamba_rollback_matches_accepted_prefix(accepted):
    mx.random.seed(71)
    config = model_case("nemotron_super_vl")["config"]
    arch = module("models.nemotron_h_nano_omni")
    # Exercise the same Metal state replay used by the released model.
    config["llm_config"]["ssm_state_size"] = 32
    model = arch.Model(arch.ModelConfig.from_dict(config)).language_model
    model.eval()
    ordinary, speculative = model.make_cache(), model.make_cache()
    prompt = mx.array([[1, 2, 3]])
    model(prompt, cache=ordinary)
    model(prompt, cache=speculative)
    block = mx.array([[4, 5, 6, 7]])
    hidden, _, states = model.speculative_verify_hidden(block, speculative)
    mx.eval(hidden)
    model.rollback_speculative_cache(speculative, states, accepted, 4)
    for i in range(accepted + 1):
        model(block[:, i : i + 1], cache=ordinary)
    equal(
        [c.state for c in speculative],
        [c.state for c in ordinary],
        atol=1e-5,
        rtol=1e-5,
    )
    probe = mx.array([[8]])
    equal(
        model(probe, cache=speculative).logits,
        model(probe, cache=ordinary).logits,
        atol=1e-5,
        rtol=1e-5,
    )


def test_deepseek_dspark_split_load_and_draft(tmp_path):
    arch = module("speculative.drafters.deepseek_v4_dspark")
    text = tiny_config("deepseek")
    cfg = arch.ModelConfig(text_config=text, **DATA["deepseek_dspark"])
    # Build the native DSpark checkpoint layout from the tiny model.
    text_config = cfg.text_config
    proj_to_w = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
    hc = {"attn_hc": "hc_attn", "ffn_hc": "hc_ffn"}
    source = {}
    for key, value in tree_flatten(arch.Model(cfg).parameters()):
        if key.startswith("markov_head."):
            # the model-level markov head lives under the last stage on disk
            source[f"mtp.{cfg.n_mtp_layers - 1}.{key}"] = value
            continue
        _, stage, body = key.split(".", 2)
        prefix = f"mtp.{stage}."
        if body.startswith("ffn.switch_mlp."):
            w = proj_to_w[body.split(".")[-2]]
            for expert in range(text_config.n_routed_experts):
                source[f"{prefix}ffn.experts.{expert}.{w}.weight"] = value[expert]
        elif body.startswith("ffn.shared_experts."):
            w = proj_to_w[body.split(".")[-2]]
            source[f"{prefix}ffn.shared_experts.{w}.weight"] = value
        elif body == "ffn.gate.e_score_correction_bias":
            source[f"{prefix}ffn.gate.bias"] = value
        elif body == "attn.wo_a.weight":
            source[f"{prefix}attn.wo_a.weight"] = (
                value.reshape(text_config.o_groups * text_config.o_lora_rank, -1)
                if value.ndim == 3
                else value
            )
        elif body.startswith("attn_hc.") or body.startswith("ffn_hc."):
            component, param = body.split(".")
            source[f"{prefix}{hc[component]}_{param}"] = value
        elif body.startswith("hc_head."):
            source[f"{prefix}hc_head_{body.split('.')[-1]}"] = value
        else:
            source[f"{prefix}{body}"] = value
    source["mtp.2.confidence_head.proj.weight"] = mx.zeros((1, 24))
    source["mtp.0.ffn.gate.bias_vl"] = mx.zeros((2,))
    settings = {**text.to_dict(), "model_type": "deepseek_v4"}
    settings.update(
        dspark_block_size=4,
        dspark_noise_token_id=1,
        dspark_target_layer_ids=[0, 1, 2],
        dspark_markov_rank=8,
    )
    config, weights, output = split_checkpoint(
        tmp_path, settings, source, separate=True
    )
    assert config["model_type"] == "deepseek_v4_dspark"
    assert config["n_mtp_layers"] == 3 and config["target_layer_ids"] == [0, 1, 2]
    assert len(list(output.glob("model-*.safetensors"))) == 3
    assert (output / "model.safetensors.index.json").exists()
    fresh = arch.Model(arch.ModelConfig.from_dict(config))
    weights = fresh.sanitize(weights)
    fresh.load_weights(list(weights.items()), strict=True)
    assert not any("confidence_head" in key or "bias_vl" in key for key in weights)
    bundled, kind = load_drafter(str(tmp_path))
    assert kind == "dflash" and isinstance(bundled, arch.Model)
    assert bundled.config.n_mtp_layers == 3
    expected = dict(tree_flatten(fresh.parameters()))
    actual = dict(tree_flatten(bundled.parameters()))
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        equal(value, expected[key])
    standalone, standalone_kind = load_drafter(str(output), kind="mtp")
    assert standalone_kind == "dflash"
    equal(dict(tree_flatten(standalone.parameters())), expected)
    target = NS(
        embed_tokens=nn.Embedding(32, 16), lm_head=nn.Linear(16, 32, bias=False)
    )
    cache = fresh.reset(target)
    tokens = fresh.draft_block(3, mx.zeros((1, 5, 48)), cache, 5, greedy)
    mx.eval(tokens)
    assert tokens.shape == (1, 4)
    assert all(0 <= token < 32 for token in tokens[0].tolist())


@parametrize("dtype", [mx.float32, mx.bfloat16])
@parametrize("batch", [1, 2])
@parametrize("quantized", [False, True])
def test_ling_mtp_verified_cache_skips_past_expert_outputs(
    dtype, batch, quantized, monkeypatch
):
    mx.random.seed(109)
    target, cfg = language("ling", inference=True)
    target.set_dtype(dtype)
    draft = mtp_drafter("ling", cfg)
    reference = mtp_drafter("ling", cfg)
    for model in (draft, reference):
        model.set_dtype(dtype)
        if quantized:
            nn.quantize(
                model,
                bits=8,
                group_size=32,
                mode="mxfp8",
                class_predicate=lambda path, module: (
                    hasattr(module, "to_quantized")
                    and module.weight.shape[-1] % 32 == 0
                    and model.quant_predicate(path, module)
                ),
            )
        model.eval()
    padding = None if batch == 1 else [2, 0]
    draft.reset(target, left_padding=padding)
    prompt = mx.broadcast_to(mx.array([[1, 2, 3, 4, 5]]), (batch, 5))
    hidden = mx.random.normal((batch, 5, cfg.hidden_size)).astype(dtype)
    bonus = mx.full((batch,), 6, mx.int32)
    draft.prefill_from_target_hidden(prompt, hidden, bonus, greedy, greedy=True)
    mx.eval(draft.parameters(), draft.draft_eval_state())

    reference.load_weights(tree_flatten(draft.parameters()))
    reference.reset(target, left_padding=padding)
    reference._cache = deepcopy(draft._cache)
    reference._next_position = draft._next_position
    experts = Mock(wraps=draft.mtp.mlp)
    monkeypatch.setattr(draft.mtp, "mlp", experts)

    for step, accepted in enumerate((0, 1, 3, 2)):
        tokens = draft.draft_block(bonus, hidden[:, -1:], None, 4, greedy, greedy=True)
        mx.eval(tokens, draft.draft_eval_state())
        experts.reset_mock()
        verified = mx.random.normal((batch, 4, cfg.hidden_size)).astype(dtype)
        next_bonus = mx.full((batch, 1), 7 + step, mx.int32)
        kept = mx.concatenate([tokens[:, :accepted], next_bonus], axis=1)

        # The oracle runs the whole NEXTN layer for the verified prefix.
        if accepted:
            reference._forward_tokens(
                tokens[:, :accepted], verified[:, :accepted], mx.int32
            )
        logits, expected_hidden = reference._forward_tokens(
            next_bonus, verified[:, accepted : accepted + 1], mx.int32
        )
        reference._set_seed_from_hidden(logits, greedy, True)
        reference._seed_hidden = expected_hidden
        draft.accept_verified_tokens_batch(
            verified, tokens, [accepted] * batch, kept.tolist(), greedy, mx.int32, True
        )
        mx.eval(draft.draft_eval_state(), reference.draft_eval_state())
        equal(draft._cache[0].state, reference._cache[0].state)
        equal(draft._seed_hidden, reference._seed_hidden)
        equal(draft._seed_token, reference._seed_token)
        equal(draft._cache[0].offset, reference._cache[0].offset)
        assert draft._next_position == reference._next_position
        assert draft._round_appended == 0
        experts.assert_called_once()
        assert experts.call_args.args[0].shape[:2] == (batch, 1)
        bonus = next_bonus[:, 0]


@parametrize("accepted", [0, 2])
def test_eagle3_draft_replay(accepted):
    arch = module("speculative.drafters.eagle3")
    cfg = arch.ModelConfig(
        transformer_layer_config=values(intermediate_size=32, head_dim=8),
        **DATA["eagle3"],
    )
    drafter = arch.Model(cfg)
    drafter.d2t = mx.arange(16, dtype=mx.int32)
    drafter.reset(NS(embed_tokens=nn.Embedding(32, 16)))
    prompt, hidden = mx.array([[1, 2, 3]]), mx.zeros((1, 4, 48))
    drafter.prefill_from_target_hidden(prompt, hidden[:, :3], 4, greedy, greedy=True)
    before = drafter._next_position
    tokens = drafter.draft_block(4, hidden[:, -1:], None, 4, greedy, greedy=True)
    assert tokens.shape == (1, 3)
    kept = tokens[0, :accepted].tolist() + [7]
    drafter.accept_verified_tokens(
        hidden, tokens, accepted, kept, greedy, mx.int32, True
    )
    mx.eval(
        drafter._seed_token, drafter._seed_hidden, [c.state for c in drafter._cache]
    )
    assert drafter._round_appended == 0
    assert drafter._next_position == before + len(kept)
    assert drafter._seed_token.shape == (1, 1)
    assert drafter._draft_to_target(mx.array([[0, 1, 3]]), mx.int32).tolist() == [
        [0, 2, 6]
    ]


def eagle3_drafter(hidden_size=16):
    arch = module("speculative.drafters.eagle3")
    cfg = arch.ModelConfig(
        transformer_layer_config=values(
            intermediate_size=32, head_dim=8, hidden_size=hidden_size
        ),
        **DATA["eagle3"],
    )
    return arch.Model(cfg)


def test_eagle3_bind_without_embed_tokens():
    # SGLang EAGLE-3 drafters ship no embedding; load_model sets it to None.
    drafter = eagle3_drafter()
    drafter.embed_tokens = None
    target_embed = nn.Embedding(32, 16)
    drafter.bind(NS(model=NS(embed_tokens=target_embed)))
    assert drafter.embed_tokens is target_embed

    drafter.embed_tokens = None
    with pytest.raises(AttributeError, match="embed_tokens"):
        drafter.bind(NS())


def test_eagle3_bind_quantized_target_embedding():
    drafter = eagle3_drafter(hidden_size=64)
    target_embed = nn.QuantizedEmbedding(32, 64)
    drafter.bind(NS(embed_tokens=target_embed))
    assert drafter.embed_tokens is target_embed

    # A target embedding with a different vocab is not shared.
    own_embed = drafter.embed_tokens = nn.Embedding(32, 64)
    drafter.bind(NS(embed_tokens=nn.QuantizedEmbedding(48, 64)))
    assert drafter.embed_tokens is own_embed


@parametrize("offsets,length", [([128], 8), ([10], 6), ([5, 8], 8), ([128, 10], 8)])
@parametrize("query_len", [1, 3])
def test_drafter_masks(offsets, length, query_len):
    masks = module("speculative.drafters.gemma4_assistant.masks")
    kv = (mx.zeros((len(offsets), 1, length, 4)),) * 2
    result = masks.make_drafter_masks(
        {kind: kv for kind in ("full_attention", "sliding_attention")},
        query_len=query_len,
        query_offset=offsets[0] if len(offsets) == 1 else mx.array(offsets),
        sliding_window=4,
        kv_valid_len=mx.array(offsets) if len(offsets) == 1 else None,
    )
    for kind, mask in result.items():
        rows = query_len if kind == "sliding_attention" else 1
        expected = np.full((len(offsets), 1, rows, length), -np.inf)
        for row, offset in enumerate(offsets):
            valid = min(offset, length)
            for query in range(rows):
                start = max(0, valid + query - 3) if kind == "sliding_attention" else 0
                expected[row, 0, query, start:valid] = 0
        assert mask.shape == expected.shape
        equal(mask, mx.array(expected))


def test_laguna_checkpoint_contract():
    arch = module("speculative.drafters.laguna_dflash.config")
    settings = values("laguna_dflash")
    config = arch.DFlashConfig.from_dict(settings)
    expected = arch.expected_laguna_dflash_weight_shapes(config)
    weights = {key: NS(shape=shape) for key, shape in expected.items()}
    arch.validate_laguna_dflash_weights(weights, config)
    arch.validate_laguna_dflash_target(
        config, target_model_config=NS(num_hidden_layers=2, vocab_size=32)
    )
    for field in ("hidden_size", "layer_types", "dflash_config"):
        malformed = dict(settings)
        del malformed[field]
        with pytest.raises(ValueError):
            arch.DFlashConfig.from_dict(malformed)
    weights["unexpected.weight"] = NS(shape=(1,))
    with pytest.raises(ValueError, match="weight keys"):
        arch.validate_laguna_dflash_weights(weights, config)


def test_speculative_prefill_filter_keeps_hidden_chunks_aligned():
    drafter = NS(config=NS(target_layer_ids=[0]))
    prefill = speculative.SpeculativePrefill("dflash", drafter)
    prefill.append(NS(hidden_states=[mx.array([[[1]], [[2]]])]))
    prefill.filter([1])
    output = prefill.finish(NS(hidden_states=[mx.array([[[3]]])]))
    assert output.hidden_states[0].tolist() == [[[2], [3]]]
    prefill.append(output)
    prefill.filter([])
    assert prefill.chunks == []


@parametrize("chunks", [(12,), (3, 5, 3, 1), (10, 2)])
def test_glimmer_dflash2_prefill_bounds_features_and_preserves_positions(chunks):
    mx.random.seed(42)
    target = dflash_target("glimmer-dflash2")
    draft = dflash_drafter("glimmer-dflash2")
    prefill = speculative.SpeculativePrefill("dflash", draft)
    features = [mx.random.normal((2, 12, 16)) for _ in range(2)]
    start = 0
    for size in chunks:
        output = NS(hidden_states=[h[:, start : start + size] for h in features])
        start += size
        if start < 12:
            prefill.append(output)
            assert sum(chunk[0].shape[1] for chunk in prefill.chunks) <= 7
    result = prefill.finish(output)
    equal(result.hidden_states, [h[:, -7:] for h in features])
    assert not prefill.chunks

    cache = BatchKVCache([0, 7])
    kv = mx.zeros((2, 1, 12, 4))
    cache.update_and_fetch(kv, kv)
    batch = speculative.make_speculative_batch(
        target,
        draft,
        [cache],
        speculative.speculative_hidden_state("dflash", result),
        draft_kind="dflash",
        first_bonus=mx.array([1, 2]),
        sampler=greedy,
        greedy_sampling=True,
    )
    assert [row.shape[1] for row in batch.hidden] == [7, 5]
    for caches, start in zip(batch.draft_caches, (5, 0)):
        assert all(c.offset == start for c in caches)
    batch_tokens = draft.draft_batch(
        [1, 2], batch.hidden, batch.draft_caches, 3, greedy, mx.int32
    )
    full = mx.concatenate(features, axis=-1)
    for i, length in enumerate([12, 5]):
        reference = draft.make_cache()
        tokens = draft.draft_block(
            i + 1, full[i : i + 1, -length:], reference, 3, greedy
        )
        equal(batch_tokens[i], tokens[0])
        for actual, expected in zip(batch.draft_caches[i], reference):
            assert actual.offset == expected.offset == length
            equal(actual.state, expected.state, atol=2e-5, rtol=2e-5)


@parametrize("padding", [[5, 0], [5, 5]])
def test_padded_prefill_chunks(padding):
    lm, cfg = language("qwen")
    recurrent = ArraysCache(2)
    recurrent.left_padding = mx.array(padding)
    caches = [recurrent, BatchKVCache(padding)]
    for step in range(2):
        ids = [[0, 0, 0 if step == 0 else 4], [1, 2, 3]]
        if padding[1] == 5:
            ids[1] = ids[0]
        hidden = lm.model(mx.array(ids), cache=caches)
        mx.eval(hidden, caches[1].state)
        assert hidden.shape == (2, 3, cfg.hidden_size)
        assert mx.isfinite(hidden).all().item()
        assert caches[1].offset.tolist() == [3 * (step + 1) - p for p in padding]
        expected_padding = (
            padding if padding[1] == 0 else [max(5 - 3 * (step + 1), 0)] * 2
        )
        assert caches[1].left_padding.tolist() == expected_padding


@parametrize("chunk_size", [1, 3])
def test_qwen3_5_cancelled_prefill_row_preserves_survivor_output(chunk_size):
    lm, _ = language("qwen")
    model = lm.model
    cache = [ArraysCache(2, left_padding=[5, 0]), BatchKVCache([5, 0])]
    model(mx.array([[0, 0, 0], [1, 2, 3]]), cache=cache)
    for layer_cache in cache:
        layer_cache.filter(mx.array([0]))

    singleton_cache = [ArraysCache(2), KVCache()]
    pending = mx.array([[0, 0, 4]])
    for start in range(0, pending.shape[1], chunk_size):
        actual = model(pending[:, start : start + chunk_size], cache=cache)
    expected = model(mx.array([[4]]), cache=singleton_cache)
    assert mx.array_equal(actual[:, -1:], expected).item()

    actual = model(mx.array([[5]]), cache=cache)
    expected = model(mx.array([[5]]), cache=singleton_cache)
    assert mx.array_equal(actual, expected).item()


def test_mtp_batch_filter_keeps_survivor_rope_deltas():
    """A finished row's M-RoPE delta must leave the batch with its row: the
    continuous-batching filter drops the row from the caches and the drafter,
    and the target's stored per-row deltas are sliced with ``[:batch_size]``
    on the next verify, so an unfiltered store hands a surviving row the
    finished row's position offset. The survivor must keep its own delta and
    match the plain autoregressive continuation."""

    def build():
        mx.random.seed(23)
        lm, cfg = language("qwen", inference=True)
        lm.eval()
        return lm, cfg

    prompt = mx.array([[1, 5, 2, 7], [1, 5, 2, 7]])
    model, config = build()
    drafter = mtp_drafter("qwen", config)
    drafter.eval()
    caches = [ArraysCache(2, left_padding=[0, 0]), BatchKVCache([0, 0])]
    out = model(prompt, cache=caches, return_hidden=True, return_shared_kv=True)
    first = greedy(out.logits[:, -1])
    # distinct per-row deltas, as images of different grid sizes would leave
    model._rope_deltas = mx.array([[0], [1000]], dtype=mx.int32)
    model._position_ids = None
    rounds = mtp._mtp_rounds_batch(
        model,
        drafter,
        caches,
        out.hidden_states[-1],
        {},
        prompt_tokens=prompt,
        first_bonus=first,
        max_tokens=8,
        sampler=greedy,
        draft_block_size=4,
        greedy_sampling=True,
        stop_check=lambda row, _token: row == 0,
    )
    survivor = [first[1].item()]
    survivor += [tokens[1] for tokens, _ in rounds if tokens[1] is not None]
    assert model._rope_deltas.tolist() == [[1000]]

    reference_model, _ = build()
    cache = reference_model.make_cache()
    token = greedy(reference_model(prompt[1:2], cache=cache).logits[:, -1])
    reference_model._rope_deltas = mx.array([[1000]], dtype=mx.int32)
    reference_model._position_ids = None
    reference = [token.item()]
    for _ in range(7):
        token = greedy(reference_model(token[:, None], cache=cache).logits[:, -1])
        reference.append(token.item())
    assert survivor == reference


@parametrize(
    "family,accepted", [("qwen", [1, 0]), ("qwen", [1, 1]), ("deepseek", [0, 0])]
)
def test_batched_drafter_commit_and_filter(family, accepted):
    cfg = tiny_config(family)
    drafter = mtp_drafter(family, cfg)
    target = NS(model=NS(embed_tokens=nn.Embedding(cfg.vocab_size, cfg.hidden_size)))
    qwen = family == "qwen"
    drafter.reset(
        NS(language_model=target), **({"left_padding": [0, 0]} if qwen else {})
    )
    position = mx.array([4, 4]) if qwen else 3
    valid = mx.full((2,), 4) if qwen else 4
    drafter.set_shared_kv({}, kv_offset=4, position=position, kv_valid_len=valid)
    shape = (cfg.hc_mult, 16) if family == "deepseek" else (16,)
    tokens = drafter.draft_block(
        mx.array([7, 8]),
        mx.zeros((2, 1, *shape)),
        None,
        3,
        greedy,
        mx.int32,
        greedy=True,
    )
    kept = [tokens[i, :n].tolist() + [5 + i] for i, n in enumerate(accepted)]
    drafter.accept_verified_tokens_batch(
        mx.zeros((2, 3, *shape)),
        tokens,
        accepted=accepted,
        new_tokens=kept,
        sampler=greedy,
        token_dtype=mx.int32,
        greedy=True,
    )
    mx.eval(drafter._seed_token, drafter._cache[0].state)
    assert drafter._round_appended == 0
    assert drafter._seed_token.shape == (2, 1)
    assert drafter._seed_hidden.shape == (2, 1, *shape)
    if qwen:
        assert drafter._cache[0].offset.tolist() == [n + 1 for n in accepted]
        assert drafter._cache[0].left_padding.tolist() == (
            [1, 2] if accepted == [1, 0] else [0, 0]
        )
        drafter.filter_batch(mx.array([1]))
        assert drafter._cache[0].keys.shape[0] == 1
        assert drafter._cache[0].left_padding.tolist() == [0]
        assert drafter._cache[0].offset.tolist() == [1 + accepted[1]]
        assert drafter._next_position.tolist() == [5 + accepted[1]]
        assert drafter._seed_token.shape == (1, 1)
    else:
        assert drafter._cache[0].offset == 1
        assert drafter._next_position == 5


@parametrize("layout", ["full_attention", "sliding_attention"])
@parametrize("nested", [False, True])
def test_gemma_dspark_contract_and_attention(layout, nested):
    arch = module("speculative.drafters.gemma4_dspark.gemma4_dspark")
    settings = values(
        "gemma_dspark",
        layer_types=[layout],
        rope_parameters={layout: dict(rope_theta=10000.0, rope_type="default")},
    )
    draft = deepcopy(DATA["gemma_dspark_draft"])
    settings.update({"dflash_config": draft} if nested else draft)
    cfg = arch.ModelConfig.from_dict(settings)
    assert (cfg.model_type, cfg.backbone_model_type) == ("gemma4_dspark", "gemma4_text")
    assert (cfg.proposal_length, cfg.block_size, cfg.target_layer_ids) == (3, 4, [0])
    drafter = arch.Model(cfg)
    layer = drafter.layers[0]
    result = layer(mx.zeros((1, 2, 16)), mx.zeros((1, 3, 16)), drafter.rope, KVCache())
    mx.eval(result)
    assert result.shape == (1, 2, 16) and mx.isfinite(result).all().item()
    assert hasattr(layer.self_attn, "v_proj") == (layout == "sliding_attention")
    assert cfg.final_logit_softcapping == 30.0
    for key, value in [
        ("mask_token_id", 32),
        ("target_layer_ids", [2]),
        ("markov_rank", 0),
    ]:
        malformed = deepcopy(settings)
        malformed.get("dflash_config", malformed)[key] = value
        with pytest.raises(ValueError):
            arch.ModelConfig.from_dict(malformed)


def sampling_spies(positioned):
    logits = Mock(side_effect=lambda hidden: hidden)
    sample = Mock(side_effect=lambda logits, **kw: greedy(logits))
    target = NS(speculative_logits_from_hidden=logits)
    return target, NS(sample_target=sample) if positioned else greedy, logits, sample


@parametrize("uniform", [False, True])
@parametrize("positioned", [False, True])
@parametrize("reject_first", [False, True])
def test_deferred_acceptance(uniform, positioned, reject_first):
    target, sampler, head_calls, sample_calls = sampling_spies(positioned)
    rows = [[2, 1, 3], [1, 2, 1] if reject_first else [0, 2, 1]]
    hidden = mx.eye(4)[mx.array(rows)] * 9
    walk = (
        mtp._speculative_walk_batch_deferred_uniform
        if uniform
        else mtp._speculative_walk_batch_deferred_greedy
    )
    accepted, tokens = walk(
        target,
        hidden,
        mx.array([[2, 3], [0, 2]]),
        sampler,
        budgets=[3, 2],
        row_ids=[10, 11],
        base_positions=[7, 12],
    )
    expected = (
        [0, 0]
        if reject_first and uniform
        else [1, 0] if reject_first else [1, 1] if uniform else [1, 2]
    )
    assert accepted == expected
    assert tokens == (
        [[2], [1]]
        if reject_first and uniform
        else [[2, 1], [1]] if reject_first else [[2, 1], [0, 2]]
    )
    calls = 1 if reject_first and uniform else 2 if uniform or reject_first else 3
    assert head_calls.call_count == calls
    if positioned:
        assert [
            (c.kwargs["row_ids"], c.kwargs["positions"])
            for c in sample_calls.call_args_list
        ] == [([10, 11], [7 + i, 12 + i]) for i in range(calls)]


@parametrize("family", ["glm4_moe_lite", "deepseek_v4"])
def test_native_checkpoint_layouts(tmp_path, family):
    deepseek = family == "deepseek_v4"
    cfg, weights = native_speculative_checkpoint(family)
    config, out, _ = split_checkpoint(
        tmp_path, cfg, weights, separate=deepseek, indexed=True
    )
    assert config["model_type"] == family + "_mtp" and config["block_size"] == 2
    if deepseek:
        for key in ("e_proj", "decoder.attn.wq_a"):
            assert config["quantization"][key]["mode"] == "mxfp8"
            assert out[key + ".weight"].dtype == mx.uint32
            assert key + ".scales" in out
        assert "enorm.weight" in out
        assert (
            out["decoder.ffn.switch_mlp.gate_proj.weight"].shape[0]
            == cfg["n_routed_experts"]
        )
        assert {
            "decoder.ffn.gate.e_score_correction_bias",
            "decoder.attn_hc.fn",
            "hc_head.scale",
        } <= out.keys()
    else:
        prefix = "model.mtp_block."
        assert "model.embed_tokens.weight" in out and "lm_head.weight" in out
        for key, shape in [
            ("self_attn.embed_q", (2, 4, 4)),
            ("self_attn.unembed_out", (2, 6, 4)),
            ("mlp.switch_mlp.gate_proj", (2, 4, 8)),
        ]:
            assert out[prefix + key + ".weight"].shape == shape
        assert out[prefix + "mlp.gate.e_score_correction_bias"].dtype == mx.float32
        assert not any(
            ".experts.0." in key or "rotary_emb" in key or "kv_b_proj" in key
            for key in out
        )


@parametrize("batch", [1, 2])
@parametrize("step", [1, 4])
def test_rotating_cache_commit_abort(batch, step):
    arch = module("models.cache")
    cache = (
        arch.BatchRotatingKVCache(8, [0] * batch)
        if batch > 1
        else arch.RotatingKVCache(8)
    )
    prefix = mx.broadcast_to(mx.arange(13)[None, None, :, None], (batch, 1, 13, 1))
    cache.update_and_fetch(prefix, prefix)
    reference = deepcopy(cache)
    for i, retained in enumerate((3, 1, 4, 0, None, 2)):
        incoming = mx.broadcast_to(
            (mx.arange(4) + 100 + i * 10)[None, None, :, None], (batch, 1, 4, 1)
        )
        transaction = start_speculative_cache([cache], 4)
        for start in range(0, 4, step):
            part = incoming[:, :, start : start + step]
            cache.update_and_fetch(part, part)
        if retained is None:
            transaction.abort()
        else:
            transaction.commit([retained] * batch)
            for start in range(0, retained, step):
                part = incoming[:, :, start : min(start + step, retained)]
                reference.update_and_fetch(part, part)
        assert "update_and_fetch" not in cache.__dict__
        equal(cache.state, reference.state)
        assert cache.meta_state == reference.meta_state


@parametrize("family", ["qwen3_5", "gemma4", "deepseek_v4"])
@parametrize("accepted", [[2, 2], [0, 2]])
def test_quantized_cache_rollback(family, accepted):
    cache = module("turboquant").BatchTurboQuantKVCache([0, 0], bits=3.5)
    keys = mx.arange(112, dtype=mx.float32).reshape(2, 1, 7, 8)
    cache.update_and_fetch(keys, keys + 100)
    generic = family == "deepseek_v4"
    rollback = (
        module("speculative.cache_state").rollback_speculative_cache
        if generic
        else module(
            f"models.{family}.language"
        ).LanguageModel.rollback_speculative_cache
    )
    args = ([cache], None) if generic else (None, [cache], None)
    if accepted[0] != accepted[1]:
        with pytest.raises(RuntimeError, match="uniform"):
            rollback(*args, mx.array(accepted), block_size=5)
    else:
        assert rollback(*args, mx.array(accepted), block_size=5) == 2
        assert cache._idx == 5


def test_shared_kv_padding():
    masks = module("speculative.drafters.gemma4_assistant.masks")
    keys = mx.array([0, 0, 0, 10, 11, 12, 13, 14, *range(20, 28)]).reshape(2, 1, 8, 1)
    states = masks.normalize_batched_shared_kv_states(
        {"full_attention": (keys, keys + 100)},
        kv_valid_len=mx.array([5, 8]),
        left_padding=mx.array([3, 0]),
    )
    for offset, tensor in zip((0, 100), states["full_attention"]):
        assert tensor[:, 0, :, 0].tolist() == [
            list(range(10 + offset, 15 + offset)) + [0] * 3,
            list(range(20 + offset, 28 + offset)),
        ]


def test_sparse_logits():
    arch = module("speculative.drafters.gemma4_assistant.masked_embedder")
    embedder = arch.MaskedEmbedder(
        NS(
            text_config=NS(hidden_size=2, vocab_size=8),
            num_centroids=2,
            centroid_intermediate_top_k=1,
        )
    )
    embedder.centroids.weight = mx.eye(2)
    embedder.token_ordering = mx.array([0, 2, 4, 6, 1, 3, 5, 7])
    weights = (mx.eye(2)[None] * mx.arange(1, 5)[:, None, None]).reshape(8, 2)
    hidden = mx.array([[[2.0, 0.5], [0.5, 2.0]]])
    assert (
        embedder.argmax(hidden, weights).tolist()
        == greedy(embedder(hidden, weights)).tolist()
        == [[6, 7]]
    )
    embedder.unfreeze()
    assert "token_ordering" not in dict(tree_flatten(embedder.trainable_parameters()))


def test_eagle_hot_verifier_includes_eos():
    class Backbone:
        embed_tokens = NS(
            weight=mx.array(
                [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 2.0], [3.5, -0.5]]
            )
        )

        def __call__(self, inputs, cache, capture_layer_ids, hidden_sink):
            hidden = mx.stack([inputs, inputs + 1], axis=-1).astype(mx.float32)
            hidden_sink.append(hidden)
            return hidden

    class Target:
        __module__ = "mlx_vlm.models.gemma4.language"
        config, model, final_logit_softcapping = NS(eos_token_id=4), Backbone(), None

        def logits_from_hidden(self, hidden):
            return self.model.embed_tokens.weight[None, : hidden.shape[1], :]

    result = module("speculative.eagle3")._eagle3_verify_target_hot(
        Target(),
        NS(d2t=mx.array([1, 1])),
        mx.array([[0, 1]]),
        prompt_cache=[],
        sampler=lambda logits: mx.array([[4]]),
        target_layer_ids=[1],
    )
    hidden, tokens, transaction = result
    assert hidden.tolist() == [[[0.0, 1.0], [1.0, 2.0]]]
    assert tokens.tolist() == [[1, 4]] and transaction is None


@parametrize("family", ["eagle3", "dflash"])
def test_adaptive_block_policy(family):
    if family == "eagle3":
        arch = module("speculative.eagle3")
        cfg = module("speculative.drafters.eagle3").ModelConfig(block_size=5)
        drafter = NS(config=cfg, accept_lens=[], draft_lens=[])
        assert arch._eagle3_block_settings(drafter, None) == (5, 5, False)
        cfg.adaptive_max_block_size = 12
        assert arch._eagle3_block_settings(drafter, None) == (12, 5, True)
        cases = [
            ([], [], 5, 5),
            ([0, 0, 1, 1, 0, 1], [4] * 6, 5, 12),
            ([4, 0, 4, 0, 4, 0, 4], [4] * 7, 5, 8),
            ([0, 0, 0, 1, 1, 1], [11] * 6, 12, 8),
        ]
        choose = lambda: arch._eagle3_next_block_size(
            drafter, 12, 5, 128, adaptive=True
        )
    else:
        drafter = NS()
        cases = [
            ([], [], 16, 16),
            ([1, 2], [15, 7], 16, 4),
            ([3, 2, 1, 3], [3] * 4, 4, 4),
        ]
        choose = lambda: module("speculative.utils")._dflash_next_block_size(
            drafter, 16, 20
        )
    for accepted, drafted, previous, expected in cases:
        drafter.accept_lens, drafter.draft_lens = accepted, drafted
        drafter._adaptive_block_size = previous
        assert choose() == expected


@parametrize("batch", [1, 4])
@parametrize("length", [3, 7, 8])
@parametrize("bits", [4, 5])
def test_wide_quantized_verifier(batch, length, bits):
    mx.random.seed(43)
    linear = bf16_parameters(
        nn.QuantizedLinear(6144, 32, bias=False, group_size=64, bits=bits)
    )
    inputs = mx.random.normal((batch, length, 6144)).astype(mx.bfloat16)
    # This verifier reproduces native GEMV separately for every token and row.
    expected = verifier_linear._target_verify_singletons(linear, inputs)
    actual = verifier_linear._target_verify_linear(linear, inputs)
    equal(actual, expected)
    equal(
        verifier_linear._target_verify_quantized_argmax(linear, inputs),
        greedy(expected),
    )


@parametrize("batch,length", [(1, 1), (1, 3), (2, 3)])
@parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_scaled_quantized_verifier(batch, length, dtype):
    mx.random.seed(43)
    linears = [
        ScaledQuantizedLinear(
            nn.QuantizedLinear.from_linear(
                nn.Linear(512, 128, bias=bias), group_size=16, bits=4, mode="nvfp4"
            ),
            mx.array(0.37),
            scale_name,
        )
        for bias, scale_name in [
            (False, "weight_scale_2"),
            (True, "weight_global_scale"),
        ]
    ]
    inputs = mx.random.normal((batch, length, 512)).astype(dtype)
    expected = [
        verifier_linear._target_verify_singletons(linear, inputs) for linear in linears
    ]
    for linear, reference in zip(linears, expected):
        equal(verifier_linear._target_verify_linear(linear, inputs), reference)
    equal(verifier_linear._target_verify_linears(linears, inputs), expected)


def test_glm_mtp_native_weight_fusion():
    cfg = tiny_config("glm")
    arch = module("speculative.drafters.glm5_next_mtp")
    shapes = deepcopy(DATA["glm_fusion_shapes"])
    for expert in range(cfg.n_routed_experts):
        for proj in ("gate", "up", "down"):
            shapes[f"mlp.experts.{expert}.{proj}_proj"] = (
                (16, 8) if proj == "down" else (8, 16)
            )
    weights = {
        f"mtp_block.{key}.weight": mx.arange(prod(shape))
        .reshape(shape)
        .astype(mx.float32)
        for key, shape in shapes.items()
    }
    out = arch.Model.sanitize(NS(args=cfg), weights.copy())
    expected = deepcopy(DATA["glm_fused_shapes"])
    for key, shape in expected.items():
        assert out[f"mtp_block.{key}.weight"].shape == tuple(shape)
    equal(
        out["mtp_block.mlp.switch_mlp.gate_proj.weight"][1],
        weights["mtp_block.mlp.experts.1.gate_proj.weight"],
    )


@parametrize("positioned", [False, True])
def test_single_mtp_sampling_stops_at_rejection(positioned):
    target, sampler, head_calls, sample_calls = sampling_spies(positioned)
    hidden = mx.eye(4)[mx.array([[2, 3, 1, 0]])] * 9
    verify = mtp._MTPVerifyResult(hidden=hidden, shared_kv_states={})
    accepted, tokens = mtp._mtp_acceptance_walk(
        target,
        verify,
        mx.array([[2, 1, 3]]),
        sampler,
        budget=4,
        row_id=5,
        base_position=7 if positioned else None,
    )
    assert (accepted, tokens) == (1, [2, 3])
    assert head_calls.call_count == (1 if positioned else 2)
    assert [
        (c.kwargs["row_ids"], c.kwargs["positions"])
        for c in sample_calls.call_args_list
    ] == ([([5] * 4, [7, 8, 9, 10])] if positioned else [])


@parametrize(
    "batch,uniform,greedy_mode,positioned,expected",
    [
        (1, False, False, False, False),
        (2, False, True, False, False),
        (2, False, False, False, True),
        (2, False, False, True, False),
        (2, True, True, True, True),
    ],
)
def test_batch_sampling_policy(batch, uniform, greedy_mode, positioned, expected):
    sampler = NS(sample_target=greedy) if positioned else greedy
    assert (
        module("speculative.mtp")._mtp_use_uniform_deferred_walk(
            NS(requires_uniform_batch_acceptance=uniform),
            n_active=batch,
            greedy_sampling=greedy_mode,
            sampler=sampler,
        )
        is expected
    )


def test_mixed_positions_keep_shared_kv_and_round_aligned():
    calls, rounds = [], []
    keys = mx.array([10.0, 20.0]).reshape(2, 1, 1, 1)
    shared = {"full_attention": (keys, mx.zeros_like(keys))}
    drafter = NS(_shared_kv=shared, _draft_round=4)

    def set_shared(states, kv_offset, position=None, kv_valid_len=None, **kwargs):
        drafter._shared_kv = states
        calls.append((kv_offset, position, kv_valid_len))

    def draft(bonus, hidden, cache, block_size, sampler, dtype):
        rounds.append(drafter._draft_round)
        drafter._draft_round += 1
        base = drafter._shared_kv["full_attention"][0].item()
        return mx.full((1, block_size - 1), base + bonus, dtype=dtype)

    drafter.set_shared_kv, drafter.draft_block = set_shared, draft
    tokens = module("speculative.mtp")._mtp_draft_block_active(
        drafter, [3, 7], mx.zeros((2, 1, 1)), 2, greedy, mx.int32, positions=[11, 12]
    )
    assert tokens.tolist() == [[13], [27]]
    assert rounds == [4, 4] and drafter._draft_round == 5
    assert calls[:2] == [(11, 10, 11), (12, 11, 12)]
    assert calls[2][0] == 12 and calls[2][1].tolist() == [10, 11]
    assert calls[2][2].tolist() == [11, 12] and drafter._shared_kv is shared


def test_shared_kv_metadata_and_rotating_prompt_cache():
    mtp, cache_module = module("speculative.mtp"), module("models.cache")
    keys = mx.arange(4, dtype=mx.float32).reshape(1, 1, 4, 1)
    cache = NS(state=(keys, keys + 1, "metadata"))
    target = NS(model=NS(layers=[NS(layer_type="full_attention")]))
    shared = mtp._mtp_shared_kv_from_prompt_cache(target, [cache])
    assert shared["full_attention"][0] is keys
    equal(shared["full_attention"][1], keys + 1)
    rotating = cache_module.RotatingKVCache(4, keep=0)
    rotating.update_and_fetch(keys, keys)
    caches = [cache_module.CacheList(rotating, cache_module.PoolingCache(4))]
    mtp._buffer_mtp_target_cache(caches, NS(config=NS(block_size=3)), None)
    assert isinstance(caches[0][0], cache_module.BufferedRotatingKVCache)
    assert isinstance(caches[0][1], cache_module.PoolingCache)
    equal(caches[0][0].state[0], keys)


def test_rotating_ragged_commit_masks_rejected_tokens():
    cache = module("models.cache").BatchRotatingKVCache(8, [0, 0])
    prefix = mx.broadcast_to(mx.arange(12)[None, None, :, None], (2, 1, 12, 1))
    cache.update_and_fetch(prefix, prefix)
    transaction = start_speculative_cache([cache], 4)
    incoming = mx.broadcast_to(mx.arange(100, 104)[None, None, :, None], (2, 1, 4, 1))
    cache.update_and_fetch(incoming, incoming)
    transaction.commit([3, 1])
    assert cache.offset.tolist() == [15, 13]
    mask = cache.make_mask(1)
    next_kv = mx.full((2, 1, 1, 1), 200)
    keys, _ = cache.update_and_fetch(next_kv, next_kv)
    for row, retained in enumerate((3, 1)):
        visible = mx.where(mask[row, 0, 0], keys[row, 0, :, 0], -1)
        expected = list(range(12)) + list(range(100, 100 + retained)) + [200]
        assert sorted(x for x in visible.tolist() if x >= 0) == sorted(expected[-8:])


@parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@parametrize("initial_length,decode", [(3, 0), (8, 0), (8, 3), (17, 1)])
@parametrize("block", [2, 3, 8])
def test_rotating_prefix_kernel_matches_independent_replay(
    dtype, initial_length, decode, block, monkeypatch
):
    from mlx_vlm.models.cache import BatchRotatingKVCache
    from mlx_vlm.speculative import cache_kernels

    base = BatchRotatingKVCache(8, [0, 2, 1, 0])
    keys = mx.random.normal((4, 2, initial_length, 16)).astype(dtype)
    values = mx.random.normal((4, 2, initial_length, 24)).astype(dtype)
    base.update_and_fetch(keys, values)
    for _ in range(decode):
        base.update_and_fetch(keys[:, :, :1], values[:, :, :1])
    actual, reference = deepcopy(base), deepcopy(base)
    for lengths in (
        [block, 1, block - 1, 0],
        [1] * 4,
        [block] * 4,
        [0] * 4,
        [block - 1] * 4,
    ):
        k = mx.random.normal((4, 2, block, 16)).astype(dtype)
        v = mx.random.normal((4, 2, block, 24)).astype(dtype)
        a = start_speculative_cache([actual], block)
        b = start_speculative_cache([reference], block)
        actual.update_and_fetch(k, v)
        reference.update_and_fetch(k, v)
        a.commit(lengths)
        with monkeypatch.context() as patch:
            patch.setattr(cache_kernels, "commit_rotating_prefix", lambda *args: False)
            b.commit(lengths)
        equal(actual.state, reference.state, atol=0, rtol=0)
        assert actual.meta_state == reference.meta_state
        assert "update_and_fetch" not in actual.__dict__
    # Retained cache rows remain usable after filtering and snapshot/restore.
    actual.filter([3, 1])
    reference.filter([3, 1])
    actual = deepcopy(actual)
    a, b = start_speculative_cache([actual], block), start_speculative_cache(
        [reference], block
    )
    actual.update_and_fetch(k[[3, 1]], v[[3, 1]])
    reference.update_and_fetch(k[[3, 1]], v[[3, 1]])
    a.commit([block, 0])
    with monkeypatch.context() as patch:
        patch.setattr(cache_kernels, "commit_rotating_prefix", lambda *args: False)
        b.commit([block, 0])
    equal(actual.state, reference.state, atol=0, rtol=0)
    assert actual.meta_state == reference.meta_state


@parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@parametrize("total", [2, 3, 8])
@parametrize("has_initial", [False, True])
def test_temporal_prefix_selection_strides_and_zero_acceptance(
    dtype, total, has_initial, monkeypatch
):
    from mlx_vlm.speculative import cache_kernels

    # Views retain nontrivial batch, time and feature strides.
    states = mx.random.normal((4, total + 1, 3, 38)).astype(dtype)[..., ::2]
    middle, final = states[:, 1:total], states[:, total]
    initial = states[:, 0] if has_initial else None
    lengths = [0, 1, total - 1, total]
    record = ("states", middle, final)
    actual = ArraysCache._select_speculative_states(record, initial, lengths, total)
    with monkeypatch.context() as patch:
        patch.setattr(cache_kernels, "select_temporal_states", lambda *args: None)
        expected = ArraysCache._select_speculative_states(
            record, initial, lengths, total
        )
    equal(actual, expected, atol=0, rtol=0)


def test_temporal_prefix_selection_retains_promoted_initial_dtype():
    initial = mx.full((4, 3), 1.001, mx.float32)
    middle = mx.full((4, 1, 3), 2, mx.bfloat16)
    final = mx.full((4, 3), 3, mx.bfloat16)
    output = ArraysCache._select_speculative_states(
        ("states", middle, final), initial, [0, 1, 2, 0], 2
    )
    assert output.dtype == mx.float32
    equal(
        output,
        mx.concatenate(
            [
                initial[:1],
                middle[1, :1].astype(mx.float32),
                final[2:3].astype(mx.float32),
                initial[3:],
            ]
        ),
        atol=0,
        rtol=0,
    )


def test_rotating_prefix_commit_retains_incoming_dtype_promotion(monkeypatch):
    from mlx_vlm.models.cache import BatchRotatingKVCache
    from mlx_vlm.speculative import cache_kernels

    actual = BatchRotatingKVCache(8, [0, 0])
    old = mx.ones((2, 1, 12, 16), mx.bfloat16)
    actual.update_and_fetch(old, old)
    reference = deepcopy(actual)
    incoming = mx.full((2, 1, 3, 16), 1.001, mx.float32)
    a, b = start_speculative_cache([actual], 3), start_speculative_cache([reference], 3)
    actual.update_and_fetch(incoming, incoming)
    reference.update_and_fetch(incoming, incoming)
    a.commit([3, 1])
    with monkeypatch.context() as patch:
        patch.setattr(cache_kernels, "commit_rotating_prefix", lambda *args: False)
        b.commit([3, 1])
    equal(actual.state, reference.state, atol=0, rtol=0)
    assert actual.keys.dtype == actual.values.dtype == mx.float32


def test_rotating_prefix_commit_preserves_subclass_update_semantics(monkeypatch):
    from mlx_vlm.models.cache import BatchRotatingKVCache
    from mlx_vlm.speculative import cache_kernels

    class ScaledRotatingCache(BatchRotatingKVCache):
        def update_and_fetch(self, keys, values):
            return super().update_and_fetch(keys * 2, values * 2)

    actual = ScaledRotatingCache(8, [0, 0])
    prefix = mx.ones((2, 1, 12, 16))
    actual.update_and_fetch(prefix, prefix)
    reference = deepcopy(actual)
    incoming = mx.full((2, 1, 3, 16), 7.0)
    a, b = start_speculative_cache([actual], 3), start_speculative_cache([reference], 3)
    actual.update_and_fetch(incoming, incoming)
    reference.update_and_fetch(incoming, incoming)
    a.commit([3, 1])
    with monkeypatch.context() as patch:
        patch.setattr(cache_kernels, "commit_rotating_prefix", lambda *args: False)
        b.commit([3, 1])
    equal(actual.state, reference.state, atol=0, rtol=0)
    assert bool(mx.any(actual.keys == 14).item())


def test_temporal_cache_boundaries_and_failed_transactions():
    cache = ArraysCache(1)
    initial = mx.arange(6, dtype=mx.float32).reshape(2, 3)
    cache[0] = initial
    transaction = start_speculative_cache([cache], 3)
    cache[0] = initial + 3
    cache.record_speculative_states(
        0, mx.stack([initial + 1, initial + 2], 1), cache[0]
    )
    transaction.commit([0, 3])
    assert cache[0].tolist() == [initial[0].tolist(), (initial[1] + 3).tolist()]
    stale = start_speculative_cache([cache], 2)
    current = start_speculative_cache([cache], 2)
    with pytest.raises(RuntimeError, match="stale"):
        stale.commit([1, 1])
    current.abort()
    before = cache[0]
    kv = KVCache()
    keys = mx.zeros((2, 1, 2, 1))
    kv.update_and_fetch(keys, keys)
    with pytest.raises(RuntimeError, match="without temporal records"):
        with start_speculative_cache([cache, kv], 2) as transaction:
            cache[0] = before + 1
            cache._qwen3_5_lengths_info = (mx.array([3, 3]), 3)
            kv.update_and_fetch(keys, keys)
            transaction.commit([1, 1])
    assert cache[0] is before and not cache.is_speculating and kv.offset == 2
    module("models.qwen3_5.language")._qwen3_5_lengths_info(cache)
    assert not hasattr(cache, "_qwen3_5_lengths_info")


@parametrize("batch", [1, 2])
def test_glm_rejection_restores_draft_pool(batch):
    mx.random.seed(2127)
    model, cfg = language("glm")
    drafter = mtp_drafter("glm", cfg)
    drafter.eval()
    drafter.reset(model, left_padding=[0] * batch if batch > 1 else None)
    hidden = mx.random.normal((batch, 1, cfg.hidden_size))
    mx.eval(drafter._forward_tokens(mx.array([[1]] * batch), hidden, mx.int32))
    reference = deepcopy(drafter)
    tokens = drafter.draft_block(
        2 if batch == 1 else mx.full((batch,), 2), hidden, None, 4, greedy, greedy=True
    )
    mx.eval(tokens)
    assert drafter._round_appended == 3
    transaction = drafter._round_transaction
    verified = mx.random.normal((batch, 4, cfg.hidden_size))
    for candidate in (drafter, reference):
        candidate.accept_verified_tokens_batch(
            verified, tokens, [0] * batch, [[8]] * batch, greedy, greedy=True
        )
        mx.eval(candidate.draft_eval_state())
    assert not transaction.active
    actual, expected = drafter._cache[0][2], reference._cache[0][2]
    equal(mx.array(actual.offset), mx.array(expected.offset))
    assert actual.remainder == expected.remainder
    equal(actual.state, expected.state)
    equal(drafter._seed_token, reference._seed_token)
    equal(drafter._seed_hidden, reference._seed_hidden)


@parametrize("ragged", [False, True])
def test_minimax_index_cache_rollback(ragged):
    arch = module("models.minimax_m3_vl.language")
    cache = arch.MiniMaxM3BatchKVCache([0, 0]) if ragged else arch.MiniMaxM3KVCache()
    keys = mx.ones((2 if ragged else 1, 1, 5, 4))
    cache.update_and_fetch(keys, keys)
    cache.update_index_and_fetch(keys)
    rollback = arch.LanguageModel.rollback_speculative_cache
    if ragged:
        with pytest.raises(RuntimeError, match="uniform"):
            rollback(None, [cache], None, mx.array([2, 0]), block_size=4)
    else:
        assert rollback(None, [cache], None, 1, block_size=4) == 1
        assert cache.offset == cache.index_offset == 3


@parametrize("batch", [1, 2])
def test_chunked_prefill_retains_all_drafter_features(batch):
    model, _ = language("deepseek")
    model.eval()
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7]] * batch)
    drafter = NS(config=NS(target_layer_ids=[0]))
    cache = _make_cache(model, [0] * batch)
    expected = mx.concatenate(
        [
            model(
                tokens[:, start : start + 2], cache=cache, capture_layer_ids=[0]
            ).hidden_states[0]
            for start in range(0, 7, 2)
        ],
        axis=1,
    )
    processing = module("generate.ar").PromptProcessingBatch(
        model=model,
        uids=list(range(batch)),
        input_ids=tokens.tolist(),
        max_tokens=[8] * batch,
        inputs_embeds=model.model.embed_tokens(tokens),
        prompt_kwargs={},
        prefill_step_size=2,
        draft_model=drafter,
        draft_kind="dflash",
    )
    while processing.needs_processing():
        assert processing.prompt_step() <= 2
    generated = processing.generate(greedy, lambda *args: False, compute_logprobs=False)
    assert generated.hidden.shape[1] == tokens.shape[1]
    equal(generated.hidden, expected)


def test_argmax_fallback_does_not_append_twice():
    calls, caches = [], [ArraysCache(1)]
    caches[0][0] = mx.zeros((1, 1))

    def forward(inputs, cache):
        calls.append(inputs)
        return mx.ones((1, 2, 4)), {}, start_speculative_cache(cache, inputs.shape[1])

    target = NS(
        speculative_verify_hidden=forward,
        speculative_argmax_from_hidden=lambda h: None,
        speculative_logits_from_hidden=lambda h: h,
    )
    result = _mtp_verify_target(target, mx.array([[1, 2]]), caches, greedy)
    assert len(calls) == 1 and result.target_tokens.tolist() == [[0, 0]]
    result.abort()
    assert not caches[0].is_speculating


def test_chunked_verification_failure_restores_initial_cache():
    cache, calls = ArraysCache(1), []
    initial = mx.zeros((1, 1), dtype=mx.int32)
    cache[0] = initial

    def forward(tokens, cache):
        calls.append(tokens.shape[1])
        cache[0].update_window(0, mx.concatenate([cache[0][0], tokens], 1), 1)
        if len(calls) == 2:
            raise RuntimeError("second forward failed")
        return LanguageModelOutput(
            logits=tokens[..., None], hidden_states=[tokens[..., None]]
        )

    with pytest.raises(RuntimeError, match="second forward failed"):
        module("speculative.common").verify_forward(
            forward, mx.ones((1, 13), dtype=mx.int32), [cache]
        )
    assert calls == [8, 5] and cache[0] is initial and not cache.is_speculating


def test_qwen_quantized_cache_ragged_rollback():
    model, cfg = language("qwen", hidden_size=64, intermediate_size=128, head_dim=32)
    recurrent = ArraysCache(2)
    recurrent.left_padding = mx.array([0, 0])
    kv = module("models.cache").BatchQuantizedKVCache([0, 0], group_size=32, bits=4)
    caches = [recurrent, kv]
    mx.eval(model(mx.array([[1, 2, 3], [4, 5, 6]]), cache=caches).logits)
    hidden, shared, transaction = model.speculative_verify_hidden(
        mx.array([[7, 8, 9], [10, 11, 12]]), caches
    )
    mx.eval(hidden, kv.state)
    assert hidden.shape == (2, 3, cfg.hidden_size) and shared == {}
    assert kv._idx == 6 and kv.offset.tolist() == [6, 6]
    assert (
        model.rollback_speculative_cache(
            caches, transaction, mx.array([0, 1]), block_size=3
        )
        == 1
    )
    assert kv._idx == 5 and kv.offset.tolist() == [4, 5]
    assert kv.left_padding.tolist() == [1, 0]


def test_lfm_ragged_rollback_matches_committed_prefixes():
    mx.random.seed(5)
    model = dflash_target("dspark-lfm2").language_model
    prompt, verify = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]]), mx.array(
        [[9, 10, 11, 12], [13, 14, 15, 16]]
    )
    caches = [
        BatchKVCache([0, 0]) if layer.is_attention_layer else ArraysCache(1)
        for layer in model.model.layers
    ]
    model(prompt, cache=caches)
    out = model(verify, cache=caches, speculative_verify=True)
    model.rollback_speculative_cache(
        caches, out.gdn_states, mx.array([0, 2]), block_size=4
    )
    assert caches[1].offset.tolist() == [5, 7]
    probes, expected = mx.array([[17], [18]]), []
    for row, retained in enumerate((1, 3)):
        reference = model.make_cache()
        model(
            mx.concatenate([prompt[row], verify[row, :retained]])[None], cache=reference
        )
        expected.append(model(probes[row : row + 1], cache=reference).logits)
    equal(model(probes, cache=caches).logits, mx.concatenate(expected), atol=1e-4)


@parametrize("family", ["glm", "qwen", "ling"])
@parametrize("step", [1, 2, 5])
def test_temporal_layers_commit_each_row_prefix(family, step):
    mx.random.seed(2127)
    cfg = tiny_config(family)
    cfg.linear_head_dim = cfg.linear_key_head_dim = cfg.linear_value_head_dim = 32
    arch = module(f"models.{TINY_MODELS[family]['module']}.language")
    layer = (
        arch.Glm5NextLinearAttention(cfg)
        if family == "glm"
        else (
            arch.KimiDeltaAttention(cfg)
            if family == "ling"
            else arch.Qwen3_5GatedDeltaNet(cfg)
        )
    )
    layer.eval()
    slots = 4 if family == "ling" else 2
    cache = ArraysCache(slots, left_padding=[0] * 3)
    cache.prepare(lengths=[100] * 3)
    mx.eval(layer(mx.random.normal((3, 4, cfg.hidden_size)), cache=cache), cache.state)
    for retained in ([0, 2, 5], [3, 1, 4]):
        inputs = mx.random.normal((3, 5, cfg.hidden_size))
        reference, lengths = deepcopy(cache), cache.lengths
        states = [list(reference.state)]
        for i in range(5):
            mx.eval(layer(inputs[:, i : i + 1], cache=reference))
            states.append(list(reference.state))
        transaction = start_speculative_cache([cache], 5)
        for i in range(0, 5, step):
            mx.eval(layer(inputs[:, i : i + step], cache=cache))
        transaction.commit(retained)
        for slot in range(slots):
            expected = mx.concatenate(
                [states[n][slot][row : row + 1] for row, n in enumerate(retained)]
            )
            equal(cache[slot], expected, rtol=0, atol=1e-6)
        equal(cache.lengths, lengths - mx.array(retained))
        assert cache.history_capacity == 0 and cache.nbytes == sum(
            v.nbytes for v in cache.state
        )


@parametrize("accepted", [1, 3, [0, 2]])
def test_laguna_rollback_and_feature_capture(accepted):
    arch = module("models.laguna.language")
    cfg = module("models.laguna.config").ModelConfig(**values("laguna"))
    model = arch.LanguageModel(cfg)
    caches = model.make_cache()
    out = model(
        mx.array([[1, 2, 3, 4]]),
        cache=caches,
        capture_layer_ids=[0, 1],
        speculative_verify=True,
    )
    mx.eval(out.logits, out.hidden_states)
    assert [h.shape for h in out.hidden_states] == [(1, 4, 16)] * 2
    assert [c.offset for c in caches] == [4, 4]
    if isinstance(accepted, list):
        with pytest.raises(RuntimeError, match="uniform"):
            model.rollback_speculative_cache(caches, None, accepted, block_size=4)
        assert [c.offset for c in caches] == [4, 4]
    else:
        model.rollback_speculative_cache(caches, None, accepted, block_size=4)
        assert [c.offset for c in caches] == [accepted + 1] * 2


@parametrize("from_anchor", [False, True])
def test_dspark_samples_correct_proposal_positions(from_anchor):
    drafter = dflash_drafter("dspark-qwen")
    cfg = drafter.config
    cfg.sample_from_anchor = from_anchor
    drafter._hidden = Mock(
        side_effect=lambda ids, h, cache: mx.zeros((1, ids.shape[1], cfg.hidden_size))
    )
    drafter._logits = Mock(
        side_effect=lambda h: mx.zeros((1, h.shape[1], cfg.vocab_size))
    )
    proposals = drafter.draft_block(
        3, mx.zeros((1, 1, cfg.hidden_size)), [], cfg.block_size, greedy
    )
    assert drafter._hidden.call_args.args[0].tolist() == [
        [3] + [31] * (cfg.proposal_length - int(from_anchor))
    ]
    assert drafter._logits.call_args.args[0].shape[1] == cfg.proposal_length
    assert proposals.shape == (1, cfg.proposal_length)


def test_local_mask_tracks_cache_width():
    align = module("models.deepseek_v4.language")._align_local_mask
    trimmed = align(mx.array([[[[False, True, True, False, True]]]]), 3)
    assert trimmed.tolist() == [[[[True, False, True]]]]
    assert align(trimmed, 5).tolist() == [[[[True, True, True, False, True]]]]


@parametrize(
    "family,reconcile",
    [("qwen4_exp_mtp", True), ("deepseek_v4_mtp", True), ("gemma4_assistant", False)],
)
def test_drafter_batch_capabilities(family, reconcile):
    model = module(f"speculative.drafters.{family}").Model
    assert model.supports_continuous_batching is True
    assert model.requires_verified_token_reconciliation is reconcile
    if reconcile:
        base = module("speculative.drafters.mtp_base").AutoregressiveMTPDraftModel
        assert "supports_continuous_batching" not in vars(model)
        assert "requires_verified_token_reconciliation" not in vars(model)
        assert model.filter_batch is base.filter_batch
        assert callable(model.accept_verified_tokens_batch)


def test_mtp_filter_batch_reorders_seed_cache_and_positions():
    drafter = module("speculative.drafters.mtp_base").AutoregressiveMTPDraftModel(NS())
    drafter._seed_token = mx.array([[10], [20], [30]])
    drafter._seed_hidden = mx.array([[[1]], [[2]], [[3]]])
    drafter._next_position = mx.array([4, 5, 6])
    keys = mx.arange(6).reshape(3, 1, 2, 1)
    drafter._cache = [KVCache()]
    drafter._cache[0].state = keys, keys + 10

    drafter.filter_batch([2, 0])
    assert drafter._seed_token.tolist() == [[30], [10]]
    assert drafter._seed_hidden.tolist() == [[[3]], [[1]]]
    assert drafter._next_position.tolist() == [6, 4]
    equal(drafter._cache[0].state, (keys[[2, 0]], keys[[2, 0]] + 10))


def test_filter_batch_keeps_padding_and_positions():
    drafter = mtp_drafter("qwen", tiny_config("qwen"))
    drafter.reset(
        NS(model=NS(embed_tokens=nn.Embedding(32, 16))), left_padding=[0, 1, 2]
    )
    keys = mx.zeros((3, 1, 2, 8))
    drafter._cache[0].update_and_fetch(keys, keys)
    drafter._next_position = mx.array([4, 5, 6])
    drafter.filter_batch([0, 2])
    assert drafter._cache[0].keys.shape[0] == 2
    assert drafter._cache[0].left_padding.tolist() == [0, 2]
    assert drafter._cache[0].offset.tolist() == [2, 0]
    assert drafter._next_position.tolist() == [4, 6]


def test_speculative_dispatch_errors_and_hidden_state():
    with pytest.raises(ValueError):
        speculative.get_speculative_rounds_batch("nope")
    for kind in ("eagle3", "nope"):
        with pytest.raises(ValueError, match="Shared speculative batches"):
            speculative.make_speculative_batch(
                None, None, [], None, draft_kind=kind, first_bonus=None, sampler=None
            )
    hidden = [mx.zeros((1, 1, 4)), mx.ones((1, 1, 4))]
    assert (
        speculative.speculative_hidden_state("mtp", NS(hidden_states=hidden))
        is hidden[-1]
    )


def test_speculative_lifetime_counters_survive_reset():
    drafter = NS(accept_lens=[], draft_lens=[])
    snapshot = common.speculative_stats_snapshot(drafter)
    assert common.speculative_stats_since(drafter, snapshot) == (None, None, None)
    common._record_speculative_round(drafter, 3, 7)
    common._record_speculative_round(drafter, 2.5, 7)
    drafter.accept_lens, drafter.draft_lens = [], []
    common._record_speculative_round(drafter, 1.5, 7)
    assert common.speculative_stats_since(drafter, snapshot) == (3, 7, 21)
    snapshot = common.speculative_stats_snapshot(drafter)
    common._record_speculative_round(drafter, 2, 7)
    assert common.speculative_stats_since(drafter, snapshot) == (1, 2, 7)


def official_dspark_config(layout="speculators", **overrides):
    params = deepcopy(DATA["official_dspark"])
    if layout == "speculators":
        params["speculators_model_type"] = "dspark"
        params["aux_hidden_state_layer_ids"] = params.pop("target_layer_ids")
        del params["num_target_layers"]
    else:
        params.update(params.pop("transformer_layer_config"))
        params.update(model_type="qwen3", architectures=["Qwen3DSparkModel"])
    return params | overrides


@parametrize("layout", ["speculators", "openbmb"])
@parametrize("anchor", [True, False])
def test_official_dspark_config(layout, anchor):
    arch = module("speculative.drafters.dspark")
    raw = official_dspark_config(layout, sample_from_anchor=anchor)
    assert get_model_type(raw) == "dspark"
    cfg = arch.ModelConfig.from_dict(raw)
    assert cfg.hidden_size == 32 and cfg.target_layer_ids == [0, 1]
    assert cfg.block_size == (4 if layout == "speculators" and not anchor else 5)
    assert cfg.num_target_layers == (None if layout == "speculators" else 4)
    target = NS(
        config=NS(hidden_size=32, vocab_size=64),
        model=NS(layers=[None] * 4),
        rollback_speculative_cache=Mock(),
    )
    validate_dflash_target(cfg, target, "DSpark")
    target.model.layers = [None]
    with pytest.raises(ValueError, match="layer"):
        validate_dflash_target(cfg, target, "DSpark")


@parametrize("depth", [None, 40])
def test_dflash2_target_depth(depth):
    arch = module("speculative.drafters.dflash2")
    raw = dflash_config("dflash2")
    del raw["num_target_layers"]
    raw["dflash_config"]["target_layer_ids"] = [0, 37]
    if depth is not None:
        raw["dflash_config"]["num_target_layers"] = depth
    cfg = arch.ModelConfig.from_dict(raw)
    assert cfg.num_target_layers == depth
    target = NS(
        config=NS(hidden_size=16, vocab_size=32),
        model=NS(layers=[None] * 40),
        rollback_speculative_cache=Mock(),
    )
    validate_dflash_target(cfg, target, "DFlash2")
    target.model.layers = [None] * 37
    with pytest.raises(ValueError, match="layer"):
        validate_dflash_target(cfg, target, "DFlash2")


def test_dflash2_null_nested_depth_preserves_target_check():
    raw = dflash_config("dflash2")
    raw["num_target_layers"] = 3
    raw["dflash_config"]["num_target_layers"] = None
    arch = module("speculative.drafters.dflash2")
    drafter = arch.Model(arch.ModelConfig.from_dict(raw))
    with pytest.raises(ValueError, match="layer-count mismatch: draft=3, target=2"):
        drafter.bind(dflash_target("dflash2"))


@parametrize(
    "use_swa,top_level,expected_windows",
    [
        (True, {}, [2048, 2048]),
        (False, {}, [None, None]),
        (
            True,
            {
                "layer_types": ["sliding_attention", "full_attention"],
                "sliding_window": 8,
            },
            [8, None],
        ),
    ],
)
def test_dflash2_converted_attention_caches(use_swa, top_level, expected_windows):
    raw = dflash_config("dflash2")
    del raw["layer_types"]
    raw.update(num_hidden_layers=2, **top_level)
    raw["dflash_config"].update(use_swa=use_swa, swa_window_size=2048)
    arch = module("speculative.drafters.dflash2")
    drafter = arch.Model(arch.ModelConfig.from_dict(raw))
    for layer, cache, window in zip(
        drafter.layers, drafter.make_cache(), expected_windows, strict=True
    ):
        assert layer.self_attn.sliding_window == window
        if window is None:
            assert isinstance(cache, KVCache)
        else:
            assert isinstance(cache, RotatingKVCache)
            assert cache.max_size == window - 1


def test_dspark_keeps_checkpoint_output_head():
    arch = module("speculative.drafters.dspark")
    cfg = arch.ModelConfig.from_dict(official_dspark_config())
    draft = arch.Model(cfg)
    weights = dict(tree_flatten(draft.parameters()))
    weights["lm_head.weight"] = mx.random.normal((64, 32))
    draft.load_weights(list(draft.sanitize(weights).items()), strict=True)
    target = NS(
        config=NS(hidden_size=32, vocab_size=64),
        model=NS(layers=[None] * 4, embed_tokens=nn.Embedding(64, 32)),
        lm_head=nn.Linear(32, 64, bias=False),
        rollback_speculative_cache=Mock(),
    )
    draft.bind(target)
    equal(draft.lm_head.weight, weights["lm_head.weight"])
    assert draft.lm_head is not target.lm_head


def test_dspark_reduced_vocabulary_conditions_on_target_ids(monkeypatch):
    arch = module("speculative.drafters.dspark")
    draft = arch.Model(
        arch.ModelConfig.from_dict(official_dspark_config(draft_vocab_size=4))
    )
    weights = dict(tree_flatten(draft.parameters()))
    weights.update(
        d2t=mx.array([6, 8, 10, 12], dtype=mx.int64),
        t2d=mx.zeros((64,), dtype=mx.bool_),
    )
    weights["lm_head.weight"] = mx.zeros((4, 32))
    weights["markov_head.markov_w1.weight"] = mx.zeros((64, 8))
    for row, column in zip([63, 6, 9, 12], range(4)):
        weights["markov_head.markov_w1.weight"][row, column] = 1
    weights["markov_head.markov_w2.weight"] = mx.concatenate(
        [mx.eye(4), mx.zeros((4, 4))], axis=1
    )
    draft.load_weights(list(draft.sanitize(weights).items()), strict=True)
    monkeypatch.setattr(
        draft, "_hidden", lambda inputs, *args: mx.zeros((*inputs.shape, 32))
    )
    tokens = draft.draft_block(
        63, None, None, 5, lambda logits: mx.argmax(logits, axis=-1)
    )
    assert tokens.tolist() == [[6, 9, 12, 15]]


@parametrize("non_causal", [False, True])
def test_speculators_sliding_attention_causality(non_causal):
    arch = module("speculative.drafters.dspark")
    raw = official_dspark_config(sliding_window_non_causal=non_causal)
    raw["transformer_layer_config"].update(
        layer_types=["sliding_attention", "full_attention"], sliding_window=8
    )
    draft = arch.Model(arch.ModelConfig.from_dict(raw))
    x, context = mx.random.normal((1, 3, 32)), mx.random.normal((1, 3, 32))
    changed = mx.concatenate([x[:, :2], x[:, 2:] + 10], axis=1)
    for i, layer in enumerate(draft.layers):

        def forward(value):
            return layer.self_attn(value, context, draft.rope, draft.make_cache()[i])[
                :, 0
            ]

        difference = mx.max(mx.abs(forward(x) - forward(changed))).item()
        assert (difference < 1e-6) == (i == 0 and not non_causal)


@parametrize("family", ["mellum", "deepseek_v41"])
def test_native_split_load_and_greedy_generation(family, tmp_path):
    mx.random.seed(7)
    target = tiny_language_model(family)
    raw = target.config.to_dict()
    arch = module(
        f"speculative.drafters.{family}_{'mtp' if family == 'mellum' else 'dspark'}"
    )
    opts = {} if family == "mellum" else dict(n_mtp_layers=2, markov_rank=8)
    draft = arch.Model(arch.ModelConfig(text_config=raw, **opts))
    source = {}
    for key, value in tree_flatten(draft.parameters()):
        if family == "mellum":
            key = f"mtp.{key}"
        elif key.startswith("markov_head."):
            key = f"mtp.1.{key.replace('markov_w1', 'embed').replace('markov_w2', 'head')}"
        else:
            key = key.replace("stages.", "mtp.", 1)
        if ".switch_mlp." in key:
            for index, tensor in enumerate(value):
                stem = key.replace(".switch_mlp.", f".experts.{index}.")
                if family == "deepseek_v41":
                    stem = (
                        stem.replace("gate_proj", "w1")
                        .replace("down_proj", "w2")
                        .replace("up_proj", "w3")
                    )
                source[stem] = tensor
        elif ".attn.wo_a.weight" in key:
            source[key] = value.flatten(0, 1)
        else:
            source[key] = value
    config, weights, path = split_checkpoint(tmp_path, raw, source, separate=True)
    loaded, kind = load_drafter(str(path))
    bundled, bundled_kind = load_drafter(str(tmp_path))
    assert kind == bundled_kind == ("mtp" if family == "mellum" else "dflash")
    equal(
        dict(tree_flatten(loaded.parameters())),
        dict(tree_flatten(bundled.parameters())),
    )
    ids = mx.array([[1, 2, 3, 4, 5, 6, 7]])
    embedding = getattr(target, "model", target).embed_tokens
    outer = NS(
        language_model=target,
        config=target.config,
        get_input_embeddings=lambda ids, *args, **kwargs: InputEmbeddingsFeatures(
            inputs_embeds=embedding(ids)
        ),
    )

    def run(**kwargs):
        return [
            int(token)
            for token, _ in generate_step(
                ids, outer, None, None, max_tokens=8, temperature=0, **kwargs
            )
        ]

    assert run() == run(draft_model=loaded, draft_kind=kind, num_draft_tokens=3)
    assert loaded.draft_lens


@parametrize("name", ["qwen3_5_text", "qwen3_5_moe_text"])
def test_qwen_text_aliases_share_native_splitter(name):
    splitter = get_mtp_splitter(
        source_config={"model_type": name, "mtp_num_hidden_layers": 1}
    )
    assert splitter.output_model_type == "qwen3_5_mtp"


@parametrize("bits", [4, 8])
def test_deepseek_v41_native_packed_weights(bits):
    split = get_mtp_splitter("deepseek_v41")
    raw = tiny_language_model("deepseek_v41").config.to_dict()
    mode = f"mxfp{bits}"
    original = mx.random.normal((32, 32))
    packed, scales = mx.quantize(original, group_size=32, bits=bits, mode=mode)
    prefix = "mtp.0.main_proj" if bits == 8 else "mtp.0.ffn.experts.0.w1"
    source = {f"{prefix}.weight": packed.view(mx.uint8), f"{prefix}.scale": scales}
    if bits == 4:
        source.update(
            {k.replace("experts.0", "experts.1"): v for k, v in list(source.items())}
        )
    converted = split.transform(source, raw, False)
    name = "stages.0.main_proj" if bits == 8 else "stages.0.ffn.switch_mlp.gate_proj"
    weight, scale = converted[f"{name}.weight"], converted[f"{name}.scales"]
    if bits == 4:
        weight, scale = weight[0], scale[0]
    equal(
        mx.dequantize(weight, scale, group_size=32, bits=bits, mode=mode),
        mx.dequantize(packed, scales, group_size=32, bits=bits, mode=mode),
    )
    assert split.quantization_from_source(converted, {})[name]["mode"] == mode


def ernie_echo_case():
    from mlx_vlm.speculative.drafters.ernie5_5_mtp import Model, ModelConfig

    target = make_ernie55_model()
    draft = Model(ModelConfig(text_config=target.config))
    draft.eval()
    mx.eval(target.parameters(), draft.parameters())
    return target, draft


@pytest.mark.parametrize("length", [3, 16])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_ernie_echo_projects_only_the_next_proposal(length, batch, dtype):
    target, draft = ernie_echo_case()
    target.set_dtype(dtype)
    draft.set_dtype(dtype)
    lm = target.language_model
    prompt = mx.broadcast_to(mx.arange(length)[None], (batch, length))
    prefill = lm(prompt, cache=lm.make_cache(), return_hidden=True)
    draft.reset(lm)
    logits, hidden = draft._forward_tokens(prompt, prefill.hidden_states[-1])
    h = hidden.reshape(batch, length, lm.config.hc_mult, lm.config.hidden_size)
    expected = lm.multimax(lm.lm_head(draft.norm(draft.hc_head(h)).astype(mx.float32)))
    assert logits.shape == (batch, 1, lm.config.vocab_size)
    assert mx.allclose(logits, expected[:, -1:], atol=2e-5, rtol=2e-5).item()
    assert all(cache.offset == length for cache in draft._cache)


def distributed_echo_outputs(target, stage, barrier=None, *, warmup=False):
    """Real ECHO draft/verify/rollback collectives for the shared TP harness."""
    assert not warmup or target.sharding_group is None
    from mlx_vlm.generate.ar import _make_cache, generate_step
    from mlx_vlm.models.ernie5_5_moe import Model as TargetModel
    from mlx_vlm.speculative.drafters.ernie5_5_mtp import Model, ModelConfig

    mx.random.seed(55)
    draft = Model(ModelConfig(text_config=target.config))
    draft.set_dtype(target.model.embed_tokens.weight.dtype)
    draft.eval()
    mx.eval(draft.parameters())
    outputs = {}

    def record(key, value):
        stage(key)
        mx.eval(value, draft.draft_eval_state())
        outputs[key] = value
        if barrier is not None:
            barrier(key)

    def check_rank_tokens(key, tokens):
        # BF16 near-ties can change free-running tokens relative to the
        # unsharded model. All TP ranks must nevertheless agree exactly.
        group = target.sharding_group
        if group is not None:
            gathered = mx.distributed.all_gather(tokens.reshape(1, -1), group=group)
            mx.eval(gathered)
            assert mx.all(gathered == gathered[:1]).item(), key
        if barrier is not None:
            barrier(key)

    sampler = lambda logits: mx.argmax(logits, axis=-1)
    for batch in (1, 2):
        prompt = mx.broadcast_to(mx.arange(8)[None], (batch, 8))
        # Warm one partial acceptance; the reference and every sharded rank
        # still check all acceptance lengths and repeated generation below.
        for accepted in ((1,) if warmup else (0, 1, 2)):
            prefix = f"echo-batch={batch}-accepted={accepted}"
            caches = _make_cache(target, [2, 0]) if batch == 2 else target.make_cache()
            prefill = target(prompt, cache=caches, return_hidden=True)
            draft.reset(target)
            draft.set_shared_kv(
                {}, 8, kv_valid_len=mx.array([6, 8]) if batch == 2 else 8
            )
            bonus = mx.full((batch,), 13)
            draft.prefill_from_target_hidden(
                prompt, prefill.hidden_states[-1], bonus, sampler, greedy=True
            )
            record(prefix + "-prefill", draft._seed_hidden)
            tokens = draft.draft_block(
                bonus, prefill.hidden_states[-1][:, -1:], None, 3, sampler, greedy=True
            )
            check_rank_tokens(prefix + "-draft", tokens)
            # Teacher-force identical proposals for aligned verification and
            # replay comparisons, independently of BF16 draft-token ties.
            tokens = mx.broadcast_to(mx.array([[17, 19]]), (batch, 2))
            verify = mx.concatenate([bonus[:, None], tokens], axis=1)
            hidden, _, transaction = target.speculative_verify_hidden(verify, caches)
            record(prefix + "-verify", target.speculative_logits_from_hidden(hidden))
            # Force all acceptance lengths to exercise replay and rollback.
            new_tokens = [
                [int(t) for t in row[:accepted]] + [23] for row in tokens.tolist()
            ]
            draft.accept_verified_tokens_batch(
                hidden, tokens, [accepted] * batch, new_tokens, sampler, greedy=True
            )
            target.rollback_speculative_cache(
                caches, transaction, [accepted] * batch, 3
            )
            record(prefix + "-replay", draft._seed_hidden)
            record(
                prefix + "-next", target(mx.full((batch, 1), 23), cache=caches).logits
            )

    # The public generator must also keep draft and verifier collectives ordered.
    wrapper = TargetModel(target.config)
    wrapper.language_model = target
    wrapper.eval()
    previous = {}
    temperatures = (0.0, 0.7) if warmup else (0.0, 0.7, 0.0, 0.7)
    for repeat, temperature in enumerate(temperatures):
        mx.random.seed(17)
        tokens = []
        for step, (token, _) in enumerate(
            generate_step(
                mx.arange(8)[None],
                wrapper,
                None,
                None,
                max_tokens=3 if warmup else 9,
                temperature=temperature,
                draft_model=draft,
                draft_kind="mtp",
                draft_block_size=3,
            )
        ):
            tokens.append(int(token))
            if barrier is not None:
                barrier(f"echo-generation-{repeat}-{step}")
        check_rank_tokens(f"echo-generation-{repeat}", mx.array(tokens))
        if temperature in previous:
            assert tokens == previous[temperature]
        previous[temperature] = tokens

    caches = _make_cache(target, [2, 0])
    prompt = mx.broadcast_to(mx.arange(8)[None], (2, 8))
    prefill = target(prompt, cache=caches, return_hidden=True)
    rows = [[], []]
    for step, (tokens, _) in enumerate(
        mtp._mtp_rounds_batch(
            wrapper,
            draft,
            caches,
            prefill.hidden_states[-1],
            {},
            prompt_tokens=prompt,
            first_bonus=sampler(prefill.logits[:, -1]),
            max_tokens=3 if warmup else 8,
            sampler=sampler,
            draft_block_size=3,
            greedy_sampling=True,
        )
    ):
        for row, token in zip(rows, tokens):
            if token is not None:
                row.append(token)
        if barrier is not None:
            barrier(f"echo-batched-generation-{step}")
    check_rank_tokens("echo-batched-generation", mx.array(rows))
    return outputs


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("prompt_length", [7, 8, 10])
@pytest.mark.parametrize("accepted", [0, 2, 4])
def test_ernie_echo_rollback_matches_committed_prefix(
    batch_size, prompt_length, accepted
):
    import numpy as np

    from mlx_vlm.generate.ar import _make_cache

    target = make_ernie55_model()
    lm = target.language_model
    padding = [3, 0] if batch_size == 2 else [0]
    cache = _make_cache(lm, padding) if batch_size > 1 else lm.make_cache()
    reference = _make_cache(lm, padding) if batch_size > 1 else lm.make_cache()
    prompt = mx.broadcast_to(
        mx.arange(prompt_length)[None], (batch_size, prompt_length)
    )
    lm(prompt, cache=cache)
    lm(prompt, cache=reference)
    block = mx.broadcast_to(mx.arange(5)[None] + 15, (batch_size, 5))
    hidden, _, state = lm.speculative_verify_hidden(block, cache)
    mx.eval(hidden)
    lm.rollback_speculative_cache(cache, state, [accepted] * batch_size, 5)
    lm(block[:, : accepted + 1], cache=reference)
    probe = mx.full((batch_size, 3), 21)
    actual = lm(probe, cache=cache).logits
    expected = lm(probe, cache=reference).logits
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    assert mx.array_equal(
        mtp._mtp_cache_offset(cache), mtp._mtp_cache_offset(reference)
    )
    from mlx_vlm.models.cache import BatchPoolingCache

    for actual_layer, expected_layer in zip(cache, reference):
        for a, b in zip(actual_layer.caches, expected_layer.caches):
            if isinstance(a, BatchPoolingCache):
                # Transactions may compact unused physical pool columns. Compare
                # every row's valid history, not allocator padding.
                assert a._pool_lengths == b._pool_lengths
                assert a.remainder == b.remainder
                pairs = [
                    (a.extract(i).state, b.extract(i).state) for i in range(batch_size)
                ]
            else:
                pairs = [(a.state, b.state)]
            for actual_state, expected_state in pairs:
                for x, y in zip(
                    tree_flatten(actual_state), tree_flatten(expected_state)
                ):
                    if isinstance(x[1], mx.array) and isinstance(y[1], mx.array):
                        np.testing.assert_allclose(x[1], y[1], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("prompt_length", [7, 8])
@pytest.mark.parametrize("draft_behavior", ["learned", "accept_all", "reject_all"])
def test_ernie_echo_generation_matches_ar(prompt_length, draft_behavior):
    from mlx_vlm.generate.ar import generate_step

    target, draft = ernie_echo_case()
    prompt = mx.arange(prompt_length)[None]
    expected = [
        int(t)
        for t, _ in generate_step(
            prompt, target, None, None, max_tokens=25, temperature=0
        )
    ]
    if draft_behavior != "learned":
        original = draft.draft_block

        def force_tokens(
            last_bonus,
            hidden,
            cache,
            block_size,
            sampler,
            token_dtype=mx.int32,
            greedy=False,
        ):
            original(
                last_bonus, hidden, cache, block_size, sampler, token_dtype, greedy
            )
            position = (
                draft._cache[0].offset - draft._round_appended - prompt_length + 1
            )
            tokens = expected[position : position + block_size - 1]
            if draft_behavior == "reject_all":
                tokens = [(t + 1) % target.config.vocab_size for t in tokens]
            return mx.array([tokens])

        draft.draft_block = force_tokens
    for _ in range(2):
        actual = [
            int(t)
            for t, _ in generate_step(
                prompt,
                target,
                None,
                None,
                max_tokens=25,
                temperature=0,
                draft_model=draft,
                draft_kind="mtp",
                draft_block_size=3,
            )
        ]
        assert actual == expected
        assert draft.accept_lens
        if draft_behavior == "accept_all":
            assert draft.accept_lens == draft.draft_lens
        elif draft_behavior == "reject_all":
            assert set(draft.accept_lens) == {0}


@pytest.mark.parametrize("mode", [None, "affine", "mxfp8", "nvfp4"])
def test_ernie_echo_native_load_and_conversion_preserve_auxiliary(tmp_path, mode):
    import numpy as np

    from mlx_vlm.models.ernie5_5_moe.echo import ECHO_WEIGHT_NAMES
    from mlx_vlm.speculative.drafters import load_drafter
    from mlx_vlm.utils import load_model

    target, draft = ernie_echo_case()
    original = dict(tree_flatten(draft.parameters()))
    weights = dict(tree_flatten(target.parameters()))
    prefix = f"model.layers.{target.config.num_hidden_layers}."
    for source, dest in ECHO_WEIGHT_NAMES.items():
        value = original[dest]
        weights[prefix + source] = value.T if source == "hc_head_fn" else value
    (tmp_path / "config.json").write_text(json.dumps(target.config.to_dict()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    loaded, kind = load_drafter(str(tmp_path))
    assert kind == "mtp"
    assert resolve_drafter_kind(tmp_path, "dflash") == "mtp"
    for key, value in tree_flatten(loaded.parameters()):
        np.testing.assert_array_equal(value, original[key])
    # Ordinary conversion saves the loaded target's parameters, including echo.*.
    converted = load_model(tmp_path)
    assert converted.echo is not None
    if mode is not None:
        from mlx_vlm.quant_utils import quantize_model

        converted, config = quantize_model(
            converted,
            target.config.to_dict(),
            group_size=None,
            bits=8 if mode == "mxfp8" else 4,
            mode=mode,
        )
        original = dict(tree_flatten(converted.echo.parameters()))
        (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(converted.parameters()))
    )
    reloaded, _ = load_drafter(str(tmp_path))
    for key, value in tree_flatten(reloaded.parameters()):
        np.testing.assert_array_equal(value, original[key])
    if mode is not None:
        assert reloaded.e_proj.mode == reloaded.h_proj.mode == "mxfp8"
    converted_again = load_model(tmp_path)
    inputs = mx.arange(9)[None]
    np.testing.assert_allclose(
        converted_again(inputs).logits, converted(inputs).logits, atol=2e-5, rtol=2e-5
    )
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(target.parameters()))
    )
    with pytest.raises(ValueError, match="No MTP tensors"):
        load_drafter(str(tmp_path))


def test_ernie_echo_shared_decoder_preserves_target_router():
    target, draft = ernie_echo_case()
    original = target.layers[-1].ffn.e_score_correction_bias
    draft.e_score_correction_bias = mx.arange(
        target.config.n_routed_experts, dtype=mx.float32
    )
    draft.reset(target)
    cache = target.make_cache()
    inputs = mx.arange(9)[None]
    out = target.language_model(inputs, cache=cache, return_hidden=True)
    bonus = mx.argmax(out.logits[:, -1], axis=-1)
    draft.set_shared_kv({}, 9, kv_valid_len=9)
    draft.prefill_from_target_hidden(
        inputs, out.hidden_states[-1], bonus, lambda x: mx.argmax(x, -1), greedy=True
    )
    mx.eval(draft.draft_eval_state())
    assert target.layers[-1].ffn.e_score_correction_bias is original
    assert draft._target.layers[-1] is target.layers[-1]


def granite_docling_target_and_drafter(num_mtp_layers=3):
    from mlx_vlm.tests.test_models import TestGraniteDocling

    mx.random.seed(7)
    target = TestGraniteDocling._model()
    text_config = replace(target.config.text_config, num_mtp_layers=num_mtp_layers)
    draft = module("speculative.drafters.granite_docling_mtp")
    drafter = draft.Model(draft.ModelConfig(text_config=text_config))
    drafter.eval()
    mx.eval(drafter.parameters())
    return target, drafter


def granite_docling_mtp_reference(target, drafter, tokens, hidden):
    """Draft tokens of the head chain on a full sequence, with no cache.

    ``hidden[:, i]`` predicted ``tokens[:, i + 1]``.
    """
    lm = target.language_model
    embed = lm.model.embed_tokens
    rows = hidden
    read = tokens[:, 1:]
    drafts = []
    for k, head in enumerate(drafter.layers):
        if k > 0:
            # Head k reads one token later: the last tokens are draft tokens.
            read = mx.concatenate([read[:, 1:], drafts[-1]], axis=1)
        rows = head.predict(embed(read), rows, None)
        drafts.append(mx.argmax(lm.output_projection(rows[:, -1:]), axis=-1))
    return mx.concatenate(drafts, axis=1)


@parametrize("accepted", [[0, 0, 0], [3, 3, 0], [1, 2, 3, 0, 2]])
def test_granite_docling_mtp_cached_chain_matches_full_sequence(accepted):
    target, drafter = granite_docling_target_and_drafter()
    mx.random.seed(11)
    total = 5 + sum(a + 1 for a in accepted)
    tokens = mx.random.randint(0, 30, (1, total + 1))
    hidden = mx.random.normal((1, total, 32))
    greedy = lambda x: mx.argmax(x, -1)  # noqa: E731

    drafter.reset(target)
    drafter.prefill_from_target_hidden(
        tokens[:, :5], hidden[:, :5], tokens[0, 5].item(), greedy, greedy=True
    )
    done = 5
    for count in accepted:
        equal(
            drafter.draft_block(0, hidden[:, :1], None, 4, greedy, greedy=True),
            granite_docling_mtp_reference(
                target, drafter, tokens[:, : done + 1], hidden[:, :done]
            ),
        )
        # The verify block is the last bonus token and the accepted draft tokens.
        drafter.accept_verified_tokens(
            hidden[:, done : done + 4],
            tokens[:, done + 1 : done + 4],
            count,
            tokens[0, done + 1 : done + count + 2].tolist(),
            greedy,
            greedy=True,
        )
        done += count + 1
    equal(
        drafter.draft_block(0, hidden[:, :1], None, 4, greedy, greedy=True),
        granite_docling_mtp_reference(
            target, drafter, tokens[:, : done + 1], hidden[:, :done]
        ),
    )
    # Draft positions are removed: head k keeps one row less than head k - 1.
    sequence = drafter._sequences[0]
    drafter._trim_draft(sequence)
    assert [c.offset for c in sequence.cache] == [done, done - 1, done - 2]


def test_granite_docling_mtp_batch_rows_match_single_rows():
    target, drafter = granite_docling_target_and_drafter()
    mx.random.seed(13)
    greedy = lambda x: mx.argmax(x, -1)  # noqa: E731
    tokens = mx.random.randint(0, 30, (2, 13))
    hidden = mx.random.normal((2, 12, 32))
    padding = [0, 3]
    accepted = [3, 1]  # The rows accept different numbers of draft tokens.

    def single(row):
        pad, count = padding[row], accepted[row]
        drafter.reset(target)
        drafter.prefill_from_target_hidden(
            tokens[row : row + 1, pad:8],
            hidden[row : row + 1, pad:8],
            tokens[row, 8].item(),
            greedy,
            greedy=True,
        )
        first = drafter.draft_block(0, hidden[:1, :1], None, 4, greedy, greedy=True)
        drafter.accept_verified_tokens(
            hidden[row : row + 1, 8:12],
            tokens[row : row + 1, 9:12],
            count,
            tokens[row, 9 : 10 + count].tolist(),
            greedy,
            greedy=True,
        )
        return first, drafter.draft_block(
            0, hidden[:1, :1], None, 4, greedy, greedy=True
        )

    expected = [single(row) for row in range(2)]
    drafter.reset(target)
    drafter.prefill_from_target_hidden(
        tokens[:, :8],
        hidden[:, :8],
        tokens[:, 8],
        greedy,
        greedy=True,
        left_padding=padding,
    )
    bonus = tokens[:, 8]
    equal(
        drafter.draft_block(bonus, hidden[:, :1], None, 4, greedy, greedy=True),
        mx.concatenate([first for first, _ in expected]),
    )
    drafter.accept_verified_tokens_batch(
        hidden[:, 8:12],
        tokens[:, 9:12],
        accepted,
        [tokens[row, 9 : 10 + accepted[row]].tolist() for row in range(2)],
        greedy,
        greedy=True,
    )
    equal(
        drafter.draft_block(bonus, hidden[:, :1], None, 4, greedy, greedy=True),
        mx.concatenate([second for _, second in expected]),
    )
    drafter.filter_batch(mx.array([1]))
    assert len(drafter._sequences) == 1


def test_granite_docling_mtp_head_logits_are_not_scaled():
    target, drafter = granite_docling_target_and_drafter()
    drafter.reset(target)
    lm = target.language_model
    assert lm.logits_scaling != 1
    hidden = mx.random.normal((1, 2, 32))
    # The division would make the head distribution too flat to sample from.
    equal(
        drafter._lm_head_fn(hidden),
        lm.logits_from_hidden(hidden) * lm.logits_scaling,
    )


def test_granite_docling_mtp_load_and_split(tmp_path):
    target, reference = granite_docling_target_and_drafter()
    expected = dict(tree_flatten(reference.parameters()))
    config = {
        "model_type": "granite_docling",
        "text_config": {
            "model_type": "granite_docling_text",
            **{
                key: getattr(reference.config.text_config, key)
                for key in (
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "vocab_size",
                    "max_position_embeddings",
                    "logits_scaling",
                    "residual_multiplier",
                    "attention_multiplier",
                    "rope_parameters",
                    "num_mtp_layers",
                )
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    source = {"mtp." + key: value for key, value in expected.items()}
    # The target tensors of the same checkpoint are not part of the drafter.
    source["model.text_model.norm.weight"] = mx.ones((32,))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), source)

    drafter, kind = load_drafter(str(tmp_path))
    assert kind == "mtp"
    assert drafter.config.block_size == 4
    equal(dict(tree_flatten(drafter.parameters())), expected)
    drafter.validate_target_compatibility(target)

    output = split_mtp(str(tmp_path), str(tmp_path / "draft"))
    standalone, kind = load_drafter(str(output))
    assert kind == "mtp"
    equal(dict(tree_flatten(standalone.parameters())), expected)


@parametrize("media", ["text", "image"])
@parametrize("dtype", [mx.float32, mx.bfloat16])
@parametrize("block_size", [None, 2])
def test_granite_docling_mtp_generation_matches_autoregressive(
    media, dtype, block_size, monkeypatch
):
    from mlx_vlm.tests.test_models import TestGraniteDocling

    target, drafter = granite_docling_target_and_drafter()
    target.set_dtype(dtype)
    drafter.set_dtype(dtype)
    prefill = Mock(wraps=drafter.prefill_from_target_hidden)
    monkeypatch.setattr(drafter, "prefill_from_target_hidden", prefill)
    ids = mx.array([[1, 2, 3, 4, 5, 6]])
    pixels = None
    kwargs = {}
    if media == "image":
        ids = TestGraniteDocling._prompt(4, 2)
        pixels = mx.random.normal((1, 2, 3, 16, 16))
    common = dict(max_tokens=24, temperature=0, prefill_step_size=2, **kwargs)
    expected = [t for t, _ in generate_step(ids, target, pixels, None, **common)]
    actual = [
        t
        for t, _ in generate_step(
            ids,
            target,
            pixels,
            None,
            draft_model=drafter,
            draft_kind="mtp",
            draft_block_size=block_size,
            **common,
        )
    ]
    assert actual == expected
    # Random heads are wrong most of the time, so drafts are rejected too.
    assert drafter.draft_lens and any(
        a < d for a, d in zip(drafter.accept_lens, drafter.draft_lens)
    )
    # The heads read every prompt position, so the prompt is not chunked.
    prompt_ids, prompt_hidden = prefill.call_args.args[:2]
    assert prompt_ids.tolist() == ids.tolist()
    assert prompt_hidden.shape[1] == ids.shape[1]


def test_mistral5_ragged_rollback(mistral5_params):
    from mlx_vlm.models.mistral5 import LanguageModel, TextConfig
    from mlx_vlm.models.mistral5.config import from_consolidated

    mx.random.seed(19)
    lm = LanguageModel(
        TextConfig.from_dict(from_consolidated(mistral5_params)["text_config"])
    )
    lm.eval()
    cache = [
        ArraysCache(2, [1, 0]) if l.is_linear else BatchKVCache([1, 0])
        for l in lm.layers
    ]
    prompt = mx.array([[0, 1, 3], [1, 4, 5]])
    lm(prompt, cache=cache)
    block = mx.array([[8, 9, 10, 11], [12, 13, 14, 15]])
    hidden, _, states = lm.speculative_verify_hidden(block, cache)
    assert hidden.shape == (2, 4, 64)
    lm.rollback_speculative_cache(cache, states, [0, 2], 4)
    actual = lm(mx.array([[16], [17]]), cache=cache).logits
    for i, expected in enumerate(([1, 3, 8, 16], [1, 4, 5, 12, 13, 14, 17])):
        fresh = lm(mx.array([expected])).logits[:, -1:]
        assert mx.allclose(actual[i : i + 1], fresh, atol=2e-5).item()


@pytest.mark.parametrize("shortcut", [True, False])
def test_mistral5_native_drafter(tmp_path, mistral5_params, shortcut):
    from mlx_vlm.models.mistral5 import Model, ModelConfig
    from mlx_vlm.models.mistral5.config import from_consolidated
    from mlx_vlm.speculative.drafters.mistral5_mtp import Model as Mistral5MTPDraftModel
    from mlx_vlm.speculative.drafters.mistral5_mtp import (
        ModelConfig as Mistral5MTPConfig,
    )

    mistral5_params["mtp"]["shortcut_moe"] = shortcut
    (tmp_path / "params.json").write_text(json.dumps(mistral5_params))
    config = ModelConfig.from_dict(from_consolidated(mistral5_params))
    target = Model(config)
    original = Mistral5MTPDraftModel(Mistral5MTPConfig(config.text_config, 4))
    source = {"tok_embeddings.weight": mx.zeros((96, 64))}
    roots = {
        "pre_fc_norm_embedding": "mtp_norm_e",
        "pre_fc_norm_hidden": "mtp_norm_h",
        "fc": "mtp_linear",
        "norm": "mtp_norm",
    }
    for key, v in tree_flatten(original.parameters()):
        root, rest = key.split(".", 1)
        if root in roots:
            source[f"{roots[root]}.{rest}"] = v
        elif ".experts." in key:
            _, _, _, _, fc, field = key.split(".")
            for i in range(4):
                name = "weight" if field == "weight" else "weight_scale"
                source[f"mtp_layers.0.experts.{i}.w{fc[-1]}.{name}"] = v[i].view(
                    mx.uint8
                )
        else:
            source["mtp_layers." + rest.replace(".ffn.", ".")] = v
    mx.save_safetensors(
        str(tmp_path / "consolidated-00001-of-00001.safetensors"), source
    )
    draft, kind = load_drafter(str(tmp_path))
    assert kind == resolve_drafter_kind(tmp_path) == "mtp"
    assert draft.config.block_size == 4
    standalone = split_mtp(str(tmp_path), str(tmp_path / "draft"))
    extracted, extracted_kind = load_drafter(str(standalone))
    assert extracted_kind == "mtp"
    expected = dict(tree_flatten(original.parameters()))
    for model in (draft, extracted):
        for name, value in tree_flatten(model.parameters()):
            assert mx.array_equal(value, expected[name]).item(), name
    inputs = mx.array([[1, 2, 3, 4]])
    hidden = target.language_model(inputs, return_hidden=True).hidden_states[-1]

    def run():
        draft.reset(target)
        draft.prefill_from_target_hidden(inputs, hidden, 5, None, greedy=True)
        return draft.draft_block(5, hidden[:, -1:], None, 4, None, greedy=True)

    tokens = run()
    assert tokens.shape == (1, 3)
    assert mx.array_equal(tokens, run()).item()

    def decode(**options):
        return [
            int(token)
            for token, _ in generate_step(
                inputs,
                target,
                None,
                None,
                max_tokens=8,
                temperature=0,
                prefill_step_size=2,
                **options,
            )
        ]

    target.eval()
    assert decode(draft_model=draft, draft_kind=kind) == decode()
