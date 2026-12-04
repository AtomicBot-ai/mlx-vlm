import json
import wave
from io import BytesIO

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from mlx_vlm import load, predict
from mlx_vlm.models.qwen_audio_jev import (
    JevProcessor,
    JevStreamingSession,
    Model,
    ModelConfig,
)
from mlx_vlm.models.qwen_audio_jev.decision import Question
from mlx_vlm.models.qwen_audio_jev.processing import CHUNK_SAMPLES, decode_audio


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("jev")
    config = {
        "model_type": "qwen_audio_jev",
        "variant": "tiny",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "full_attention_interval": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 1,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6,
            "vocab_size": 300,
            "max_position_embeddings": 2048,
            "rope_parameters": {
                "type": "default",
                "rope_theta": 10000,
                "mrope_section": [2, 0, 0],
                "partial_rotary_factor": 0.25,
            },
        },
        "audio_config": {
            "encoder_dim": 32,
            "conv_dim": 24,
            "attention_heads": 2,
            "kv_heads": 1,
            "head_dim": 16,
            "intermediate_size": 64,
            "num_blocks": 2,
            "adaptor_ffn_dim": 64,
            "window_size": 33,
        },
    }
    (path / "config.json").write_text(json.dumps(config))
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(
        [
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<decide>",
            "<decide_streaming>",
        ]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<|im_end|>"
    )
    JevProcessor(tokenizer).save_pretrained(path)
    assert not (path / "mel_filters.npz").exists()
    mx.random.seed(543)
    model = Model(ModelConfig.from_dict(config))
    mx.save_safetensors(
        str(path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    return load(str(path))


def test_generated_filterbank_matches_jev(checkpoint):
    _, processor = checkpoint
    assert isinstance(processor.filters, mx.array)
    assert processor.filters.shape == (128, 201)
    # Coefficients sampled from the published mel_128 bank, from low to high Hz.
    np.testing.assert_allclose(
        processor.filters[[0, 15, 55, 127], [1, 9, 35, 195]],
        [0.012373987, 0.016933776, 0.008514906, 0.005041602],
        rtol=0,
        atol=1e-7,
    )


@pytest.mark.parametrize("length", [201, 2560, 2641])
def test_mlx_log_mel_matches_numpy(checkpoint, length):
    _, processor = checkpoint
    # Reversed NumPy inputs exercise the external-array boundary as well.
    wave = np.random.default_rng(23).standard_normal(length).astype(np.float32)[::-1]
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(wave, 200, mode="reflect"), 400
    )[::160][:-1]
    window = np.hanning(401)[:-1].astype(np.float32)
    power = np.abs(np.fft.rfft(frames * window)) ** 2
    log = np.log10(np.maximum(power @ np.asarray(processor.filters).T, 1e-10))
    expected = (np.maximum(log, log.max() - 8) + 4) / 4
    features = processor.log_mel(decode_audio(wave))
    assert isinstance(features, mx.array) and features.dtype == mx.float32
    np.testing.assert_allclose(np.asarray(features), expected, rtol=0, atol=1e-5)


def test_prompt_and_window_lengths(checkpoint):
    model, processor = checkpoint
    roles = ["reference", "comparison"]
    criteria = {"true": "yes", "false": "no"}
    question = Question.prepare(
        "same",
        {"type": "bool", "instructions": "Même voix?", "criteria": criteria},
        model.config,
    )
    prefix = processor.prefix("same", question.prompt(), roles)
    text = processor.tokenizer.decode(prefix, skip_special_tokens=False)
    assert text == (
        "<|im_start|>system\nYou are an audio decision model. Base each answer on the supplied audio.\n\n"
        '{"state":{"audio":[{"id":"audio_0","role":"reference"},{"id":"audio_1","role":"comparison"}]},'
        '"model":"qwen-audio-jev","questions":{"same":{"type":"noul","instructions":"Même voix?",'
        '"criteria":{"true":"yes","false":"no"}}}}<|im_end|>\n<|im_start|>user\n'
    )
    # Independent windows of 33 and 1 frames produce 3 + 1 audio tokens.
    counts = [model.audio_token_count(n) for n in [34, 16]]
    assert counts == [4, 1]
    ids, starts = processor.pack(prefix, counts)
    assert starts == [len(prefix) + 1, len(prefix) + 7]
    assert ids[0, len(prefix) :].tolist() == [
        processor.audio_start,
        0,
        0,
        0,
        0,
        processor.audio_end,
        processor.audio_start,
        0,
        processor.audio_end,
        processor.decide,
    ]
    speech = [mx.ones((n, 128)) for n in (34, 16)]
    assert [x.shape for x in model.encode_audio(speech)] == [(4, 32), (1, 32)]
    out = model(ids, speech, starts, counts, decision_position=ids.shape[1] - 1)
    assert out.noul_logits.shape == (1,)
    with pytest.raises(ValueError, match="span lengths"):
        model(ids, speech, starts, [3, 1], decision_position=ids.shape[1] - 1)


def test_sanitizer_shifts_only_decoder_norms_and_is_idempotent(checkpoint):
    model, _ = checkpoint
    raw = {
        "audio_encoder.conv1.conv.weight": mx.zeros((24, 128, 3)),
        "language_model.layers.0.linear_attn.conv1d.weight": mx.zeros((48, 1, 4)),
        "language_model.norm.weight": mx.array([0.001], dtype=mx.bfloat16),
        "audio_encoder.norm.weight": mx.array([0.5]),
        "language_model.layers.0.linear_attn.norm.weight": mx.array([0.25]),
    }
    weights = model.sanitize(raw)
    assert weights["audio_encoder.conv1.weight"].shape == (24, 3, 128)
    assert weights["language_model.layers.0.linear_attn.conv1d.weight"].shape == (
        48,
        4,
        1,
    )
    assert (
        weights["language_model.norm.weight"].item()
        == 1 + raw["language_model.norm.weight"].item()
    )
    assert weights["audio_encoder.norm.weight"].item() == 0.5
    assert weights["language_model.layers.0.linear_attn.norm.weight"].item() == 0.25
    for key, value in model.sanitize(weights).items():
        np.testing.assert_array_equal(np.array(value), np.array(weights[key]))
    assert model.quant_predicate("language_model.embed_tokens", None)
    assert not model.quant_predicate("audio_encoder.layers.0.self_attn.q_proj", None)
    assert not model.quant_predicate("audio_adaptor.linear1", None)
    assert not model.quant_predicate("jev_decision_head.choice", None)


def test_pcm_duration_at_mel_hop_boundary(checkpoint, monkeypatch):
    _, processor = checkpoint
    monkeypatch.setenv("PATH", "")
    source = BytesIO()
    with wave.open(source, "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", ""))
        wav.writeframes(np.zeros(3 * CHUNK_SAMPLES - 1, dtype="<i2").tobytes())
    clip = decode_audio(source)
    assert len(clip) == CHUNK_SAMPLES - 1
    assert len(decode_audio(source, streaming=True)) == CHUNK_SAMPLES
    features = processor.log_mel(clip)
    assert features.shape == (15, 128)
    np.testing.assert_allclose(np.array(features), -1.5, atol=1e-6)


def test_stereo_wav_from_path_buffer_and_url(tmp_path, monkeypatch):
    from unittest.mock import Mock

    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, 16000, 0, "NONE", ""))
        pcm = np.tile(np.array([4096, 12288], dtype="<i2"), (320, 1))
        wav.writeframes(pcm.tobytes())
    encoded = path.read_bytes()
    response = Mock(content=encoded)
    get = Mock(return_value=response)
    monkeypatch.setattr("mlx_vlm.models.qwen_audio_jev.processing.requests.get", get)
    url = "https://example.test/stereo.wav"
    for source in (path, BytesIO(encoded), url):
        samples = decode_audio(source)
        assert isinstance(samples, mx.array) and samples.dtype == mx.float32
        assert samples.shape == (320,)
        np.testing.assert_allclose(samples, 0.25, atol=1 / 32768)
    get.assert_called_once_with(url, timeout=10)


def test_named_decisions_and_mapping(checkpoint):
    model, processor = checkpoint
    rng = np.random.default_rng(27)
    wave = rng.normal(0, 0.1, CHUNK_SAMPLES).astype(np.float32)
    levels = ["poor", "fair", "good"]
    questions = {
        "label": {
            "type": "choice",
            "instructions": "What sound?",
            "criteria": ["speech", "music"],
        },
        "same": {"type": "bool", "instructions": "Same sound?"},
        "quality": {
            "type": "score",
            "instructions": "Quality?",
            "criteria": levels,
            "score_values": [1, 2, 3],
        },
    }
    result = predict(
        model,
        processor,
        None,
        questions,
        audio=[wave, wave],
        audio_roles=["reference", "comparison"],
    )
    label, same, score = result["answers"].values()
    assert sum(label["probabilities"].values()) == pytest.approx(1)
    assert label["value"] == max(label["probabilities"], key=label["probabilities"].get)
    assert same["value"] == (same["probability"] >= 0.5)
    assert score["value"] == pytest.approx(
        sum(int(i) * p for i, p in score["probabilities"].items())
    )
    assert score["metadata"]["mapped_score"] == pytest.approx(score["value"] + 1)
    assert result["usage"]["output_tokens"] == 0
    for invalid in ([1, 3, 2], [0, 1, float("nan")]):
        with pytest.raises(ValueError, match="score_values"):
            Question.prepare(
                "quality",
                {**questions["quality"], "score_values": invalid},
                model.config,
            )
    with pytest.raises(ValueError, match="reserved"):
        predict(
            model,
            processor,
            None,
            {"q": {"type": "bool", "instructions": "<decide>"}},
            audio=wave,
        )
    with pytest.raises(ValueError, match="context length"):
        processor.pack([0] * processor.max_length, [1])


def test_block_mask_and_padded_frames(checkpoint):
    model, _ = checkpoint
    encoder = model.audio_encoder
    x = mx.random.normal((1, 64, 128))
    # Leave convolutional lookahead at the first block boundary intact.
    y = mx.concatenate([x[:, :24], x[:, 24:] + 2], axis=1)
    encoded = encoder(mx.concatenate([x, y]), mx.array([64, 64]))
    np.testing.assert_allclose(
        np.array(encoded[0, :4]), np.array(encoded[1, :4]), atol=1e-5
    )
    assert not mx.allclose(encoded[0, -1], encoded[1, -1]).item()
    masked = encoder(x, mx.array([19]))
    assert mx.all(masked[:, 5:] == 0).item()


def test_stream_packet_boundaries_and_causal_cache(checkpoint):
    model, processor = checkpoint
    wave = (
        np.random.default_rng(72)
        .normal(0, 0.1, 3 * CHUNK_SAMPLES + 37)
        .astype(np.float32)
    )
    spec = {
        "type": "score",
        "instructions": "Quality now?",
        "criteria": ["low", "high"],
    }
    whole = predict(
        model,
        processor,
        None,
        {"q": spec},
        audio=wave,
        streaming=True,
        pad_final_chunk=True,
    )
    session = JevStreamingSession(model, processor, "q", spec)
    first_packet = wave[:15].copy()
    assert session.push(first_packet) == []
    first_packet[:] = 0
    assert isinstance(session.buffer, mx.array)
    np.testing.assert_array_equal(np.asarray(session.buffer), wave[:15])
    with pytest.raises(ValueError, match="finite"):
        session.push(mx.array([float("nan")]))
    steps = session.push(mx.array(wave[15:CHUNK_SAMPLES]))
    steps += session.push(wave[CHUNK_SAMPLES:])
    with pytest.raises(ValueError, match="partial|Partial"):
        session.finish()
    steps += session.finish(pad_final_chunk=True)
    assert len(steps) == 4
    assert steps[-1]["padded_samples"] == whole["padded_samples"] == CHUNK_SAMPLES - 37
    assert steps[-1]["end_sample"] == len(wave)
    for part, full in zip(steps, whole["steps"]):
        assert part["time_seconds"] == full["time_seconds"]
        assert part["response"]["answers"]["q"]["value"] == pytest.approx(
            full["response"]["answers"]["q"]["value"], abs=1e-4
        )
    with pytest.raises(ValueError, match="closed"):
        session.push(wave)
    with pytest.raises(ValueError, match="Partial"):
        predict(model, processor, None, {"q": spec}, audio=wave, streaming=True)
