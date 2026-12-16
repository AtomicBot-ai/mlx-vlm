"""ASR training: CTC math, the Trainer/CLI path, and every mlx-audio family.

Families are checked on small randomly initialized models; nothing downloads.
"""

import itertools
import math
import shlex
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_vlm.train import _load_dataset, parse_args
from mlx_vlm.trainer import CoreTrainingArgs, Trainer
from mlx_vlm.trainer.asr.models import (
    FAMILIES,
    bpe_encode,
    normalize_model,
    sft_example,
)
from mlx_vlm.trainer.asr.runtime import ASRDataset, audio_file
from mlx_vlm.trainer.common.model import prepare_model_for_training
from mlx_vlm.trainer.datasets.loading import RawSplit
from mlx_vlm.trainer.losses.ctc import ctc_loss

VOCAB = 16


def config(tmp_path, iters, batch_size=2):
    return CoreTrainingArgs(
        batch_size=batch_size,
        iters=iters,
        steps_per_report=iters,
        steps_per_eval=iters,
        adapter_file=str(tmp_path / "adapters.safetensors"),
    )


# CTC loss


def brute_force_ctc(log_probs, target, blank):
    """Sum every frame alignment that collapses to the target."""
    total = 0.0
    for path in itertools.product(range(log_probs.shape[1]), repeat=len(log_probs)):
        collapsed = [k for k, _ in itertools.groupby(path) if k != blank]
        if collapsed == target:
            total += math.exp(sum(log_probs[t, k] for t, k in enumerate(path)))
    return -math.log(total)


def test_ctc_loss_matches_alignment_enumeration_and_masks_padding():
    logits = mx.random.normal((2, 5, 3), key=mx.random.key(0))
    log_probs = np.array(nn.log_softmax(logits, axis=-1))
    expected = [
        brute_force_ctc(log_probs[0], [1, 1], blank=0),
        brute_force_ctc(log_probs[1, :3], [2], blank=0),
    ]
    targets = mx.array([[1, 1], [2, -100]])
    loss, metrics = ctc_loss(logits, targets, mx.array([5, 3]), blank_id=0)
    assert loss.item() == pytest.approx(sum(expected) / 3, rel=1e-5)
    assert metrics["weight"].item() == 3 and metrics["num_frames"].item() == 8
    gradient = mx.grad(lambda x: ctc_loss(x, targets)[0])(logits)
    assert mx.isfinite(gradient).all().item()


def test_ctc_loss_skips_targets_longer_than_their_frames():
    loss, metrics = ctc_loss(
        mx.zeros((2, 2, 3)), mx.array([[1, 1, 2], [1, -100, -100]])
    )
    assert metrics["weight"].item() == 1
    assert loss.item() == pytest.approx(
        brute_force_ctc(np.full((2, 3), -math.log(3)), [1], blank=0), rel=1e-5
    )


@pytest.mark.parametrize("targets", [[[]], [[-100, -100]]])
def test_empty_ctc_transcript_supervises_blank_frames(targets):
    logits = mx.random.normal((1, 4, 3), key=mx.random.key(2))
    lengths = mx.array([3])

    def objective(x):
        return ctc_loss(x, mx.array(targets), lengths, blank_id=2)

    (loss, metrics), grad = mx.value_and_grad(objective)(logits)

    def expected(x):
        return -nn.log_softmax(x, axis=-1)[0, :3, 2].sum()

    assert loss.item() == pytest.approx(expected(logits).item())
    assert mx.allclose(grad, mx.grad(expected)(logits), atol=1e-6).item()
    assert metrics["weight"].item() == 1 and metrics["num_tokens"].item() == 0


# Trainer and CLI, with models that define the interface themselves

SEEN = []  # (audio, language) pairs a model was asked to prepare


def features(path):
    seed = int(path.rsplit("/", 1)[-1].split(".")[0])
    return np.random.default_rng(seed).normal(size=(1, 6 + seed, 4))


class TinyDecoder(nn.Module):
    training_objective = "sft"

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(6, 8)
        self.audio = nn.Linear(4, 8)
        self.head = nn.Linear(8, 6)

    def prepare_example(self, audio, text, language="en"):
        SEEN.append((audio, language))
        ids = [int(token) for token in text.split()]
        return sft_example([0, 5], ids, input_features=features(audio))

    def forward_logits(self, input_ids, input_features):
        audio = self.audio(input_features.astype(mx.float32)).mean(axis=1)[:, None]
        return self.head(self.embedding(input_ids) + audio)


class TinyEncoder(nn.Module):
    training_objective = "ctc"
    blank_id = 5

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 6)

    def prepare_example(self, audio, text, language="en"):
        labels = [int(token) for token in text.split()]
        return {"input_features": features(audio), "labels": labels}

    def forward_logits(self, input_features):
        return self.layer(input_features.astype(mx.float32))


def rows(base_path=None):
    texts = ["1 2", "1 2 3", "3", "2 1"]
    return RawSplit(
        [{"audio": f"audio/{i}.wav", "text": text} for i, text in enumerate(texts)],
        base_path,
    )


def test_sft_trains_transcript_tokens_from_speech_rows(tmp_path):
    SEEN.clear()
    trainer = Trainer(
        TinyDecoder(),
        config(tmp_path, 30),
        task="asr",
        train_dataset=rows(tmp_path),
        eval_dataset=rows(tmp_path),
        dataset_config={"language": "de"},
        optimizer=optim.Adam(learning_rate=0.05),
    )
    before = trainer.evaluate()
    assert trainer.train()["val_loss"] < before["val_loss"]
    # Only transcript tokens are targets; audio paths resolve to the split folder.
    assert before["val_num_tokens"] == 8
    assert SEEN[0] == (str(tmp_path / "audio/0.wav"), "de")


def test_ctc_is_selected_by_the_model(tmp_path):
    trainer = Trainer(
        TinyEncoder(),
        config(tmp_path, 40),
        task="asr",
        train_dataset=rows(),
        eval_dataset=rows(),
        optimizer=optim.Adam(learning_rate=0.05),
    )
    before = trainer.evaluate()
    assert trainer.train()["val_loss"] < before["val_loss"]
    assert before["val_num_frames"] == 6 + 7 + 8 + 9
    assert before["val_num_tokens"] == 8


def test_requested_algorithm_must_match_the_model():
    with pytest.raises(ValueError, match="trains with 'ctc'"):
        Trainer(TinyEncoder(), task="asr", algorithm="sft", train_dataset=rows())


def test_cli_leaves_the_objective_to_the_model():
    args, settings = parse_args(["--model", "unused", "--task", "asr"])
    assert args.algorithm is None and type(settings) is CoreTrainingArgs


def test_documented_parakeet_command_loads_hub_jsonl_without_audio_codecs(tmp_path):
    docs = (Path(__file__).resolve().parents[2] / "docs/training.md").read_text()
    command = next(
        line
        for line in docs.replace("\\\n", " ").splitlines()
        if line.startswith("python -m mlx_vlm.train") and "parakeet-" in line
    )
    args, _ = parse_args(shlex.split(command)[3:])
    assert args.task == "asr" and args.dataset is None
    (tmp_path / "train.jsonl").write_text('{"audio":"audio/0.wav","text":"1 2"}\n')
    with patch(
        "huggingface_hub.snapshot_download", return_value=str(tmp_path)
    ) as download:
        split = _load_dataset(args)["train"]
    assert (
        download.call_args.kwargs["repo_id"]
        == "Goekdeniz-Guelmez/mlx-omni-lora-stt-tts-demo"
    )
    ASRDataset(split, TinyDecoder())[0]
    assert SEEN[-1] == (str(tmp_path / "audio/0.wav"), "en")


def test_hugging_face_audio_columns_reach_the_model_as_files(tmp_path):
    import wave

    from datasets import Audio, Dataset

    path = str(tmp_path / "0.wav")
    with wave.open(path, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(24000)
        file.writeframes(b"\0\0" * 240)
    rows = Dataset.from_dict({"audio": [path], "text": ["1 2"]})
    SEEN.clear()
    ASRDataset(rows.cast_column("audio", Audio()), TinyDecoder())[0]
    # The file goes to the model, whose loader resamples it.
    assert SEEN == [(path, "en")]
    # Embedded bytes without a local file are written to a temporary file.
    record = {"path": "gone/0.wav", "bytes": Path(path).read_bytes()}
    assert Path(audio_file(record)).read_bytes() == record["bytes"]


# Normalization helpers


def test_sft_example_supervises_only_the_transcript():
    example = sft_example([5, 6], [1, 2, 3], input_features=mx.zeros((1, 2)))
    assert example["input_ids"].tolist() == [5, 6, 1, 2, 3]
    assert example["completion_mask"].tolist() == [0, 0, 1, 1, 1]


def test_bpe_encode_merges_in_vocabulary_order():
    vocabulary = ["<unk>", "▁", "a", "b", "c", "▁a", "ab", "▁ab"]
    assert bpe_encode("ab c", vocabulary) == [7, 1, 4]
    assert bpe_encode("AB?", vocabulary) == [7]
    assert bpe_encode("  ", vocabulary) == []


def test_unknown_models_are_rejected_and_native_ones_pass_through():
    with pytest.raises(ValueError, match="no training normalization"):
        normalize_model(nn.Linear(2, 2))
    native = TinyEncoder()
    assert normalize_model(native) is native


# Every mlx-audio family, on a small random model

TEXT = dict(
    vocab_size=VOCAB,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=8,
)
WHISPER_ENCODER = dict(
    num_mel_bins=16,
    encoder_layers=1,
    encoder_attention_heads=2,
    encoder_ffn_dim=32,
    d_model=16,
    max_source_positions=64,
)
CONFORMER = dict(
    feat_in=16,
    n_layers=1,
    d_model=16,
    n_heads=2,
    subsampling_conv_channels=4,
    conv_kernel_size=3,
)
SANM = dict(
    output_size=16,
    attention_heads=2,
    linear_units=32,
    num_blocks=1,
    tp_blocks=1,
    kernel_size=3,
)


@dataclass
class Case:
    model: nn.Module
    inputs: dict
    audio_count: int = 0  # audio placeholder tokens in the prompt (sft)
    encoder_prefix: str = "encoder."


def qwen3_asr():
    from mlx_audio.stt.models.qwen3_asr.config import ModelConfig
    from mlx_audio.stt.models.qwen3_asr.qwen3_asr import Qwen3ASRModel

    audio = dict(WHISPER_ENCODER, output_dim=16, downsample_hidden_size=4)
    del audio["max_source_positions"]
    model = Qwen3ASRModel(
        ModelConfig(audio_token_id=7, audio_config=audio, text_config=TEXT)
    )
    inputs = dict(
        input_features=mx.random.normal((1, 16, 32)),
        feature_attention_mask=mx.ones((1, 32), dtype=mx.int32),
    )
    count = model.get_audio_features(*inputs.values()).shape[0]
    return Case(model, inputs, count, "audio_tower.")


def qwen2_audio():
    from mlx_audio.stt.models.qwen2_audio.config import ModelConfig
    from mlx_audio.stt.models.qwen2_audio.qwen2_audio import Model

    model = Model(
        ModelConfig(audio_token_id=7, audio_config=WHISPER_ENCODER, text_config=TEXT)
    )
    features = mx.random.normal((1, 16, 32))
    count = model.get_audio_features(features).shape[1]
    return Case(model, dict(input_features=features), count, "audio_tower.")


def higgs_audio_3():
    from mlx_audio.stt.models.higgs_audio_3.config import ModelConfig
    from mlx_audio.stt.models.higgs_audio_3.higgs_audio_3 import Model

    model = Model(
        ModelConfig(
            audio_in_token_idx=7,
            audio_encoder_config=WHISPER_ENCODER,
            text_config=TEXT,
        )
    )
    features = mx.random.normal((1, 16, 32))
    count = model.get_audio_features(features).shape[1]
    return Case(model, dict(input_features=features), count, "audio_tower.")


def whisper():
    from mlx_audio.stt.models.whisper.whisper import Model, ModelDimensions

    model = Model(ModelDimensions(16, 16, 16, 2, 1, 16, 32, 16, 2, 1), dtype=mx.float32)
    return Case(model, dict(input_features=mx.random.normal((1, 32, 16))))


def canary():
    from mlx_audio.stt.models.canary.canary import Model
    from mlx_audio.stt.models.canary.config import ModelConfig

    decoder = dict(num_layers=1, hidden_size=16, num_attention_heads=2, inner_size=32)
    model = Model(
        ModelConfig(
            vocab_size=VOCAB,
            enc_output_dim=16,
            encoder=CONFORMER,
            transf_decoder=decoder,
        )
    )
    return Case(model, dict(input_features=mx.random.normal((1, 64, 16))))


def cohere_asr():
    from mlx_audio.stt.models.cohere_asr.cohere_asr import Model
    from mlx_audio.stt.models.cohere_asr.config import ModelConfig

    decoder = dict(num_layers=1, hidden_size=16, num_attention_heads=2, inner_size=32)
    model = Model(
        ModelConfig(
            vocab_size=VOCAB,
            encoder=CONFORMER,
            transf_decoder=dict(config_dict=decoder),
            head=dict(hidden_size=16, num_classes=VOCAB),
        )
    )
    inputs = dict(
        input_features=mx.random.normal((1, 64, 16)), feature_lengths=mx.array([64])
    )
    return Case(model, inputs)


def glmasr():
    from mlx_audio.stt.models.glmasr.config import ModelConfig
    from mlx_audio.stt.models.glmasr.glmasr import Model

    model = Model(ModelConfig(whisper_config=WHISPER_ENCODER, lm_config=TEXT))
    features = mx.random.normal((1, 32, 16))
    _, count = model.audio_encoder(features)
    inputs = dict(input_features=features, audio_offsets=[[1]], audio_length=[[count]])
    return Case(model, inputs, count, "audio_encoder.")


def granite_speech():
    from mlx_audio.stt.models.granite_speech.config import ModelConfig
    from mlx_audio.stt.models.granite_speech.granite_speech import Model

    model = Model(
        ModelConfig(
            audio_token_index=7,
            window_size=4,
            downsample_rate=2,
            encoder_config=dict(
                input_dim=16,
                num_layers=1,
                hidden_dim=16,
                num_heads=2,
                dim_head=8,
                context_size=8,
                conv_kernel_size=3,
                dropout=0,
            ),
            projector_config=dict(
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                encoder_hidden_size=16,
            ),
            text_config=TEXT,
        )
    )
    features = mx.random.normal((1, 16, 16))
    count = model.get_audio_features(features).shape[1]
    return Case(model, dict(input_features=features), count)


def fun_asr_nano():
    from mlx_audio.stt.models.fun_asr_nano import Model
    from mlx_audio.stt.models.fun_asr_nano.config import FunASRNanoConfig

    adaptor = dict(encoder_dim=16, llm_dim=16, ffn_dim=32, n_layer=1, attention_heads=2)
    model = Model(
        FunASRNanoConfig(
            input_size=16,
            frontend_conf=dict(n_mels=16, lfr_m=1, lfr_n=1),
            audio_encoder_conf=SANM,
            audio_adaptor_conf=adaptor,
            text_config=TEXT,
        )
    )
    features, lengths = mx.random.normal((1, 32, 16)), mx.array([32])
    count = model.audio_adaptor(*model.audio_encoder(features, lengths))[0].shape[1]
    inputs = dict(
        input_features=features,
        feature_lengths=lengths,
        audio_positions=mx.arange(1, count + 1),
    )
    return Case(model, inputs, count, "audio_encoder.")


def moss_transcribe_diarize():
    from mlx_audio.stt.models.moss_transcribe_diarize.config import ModelConfig
    from mlx_audio.stt.models.moss_transcribe_diarize.moss_transcribe_diarize import (
        Model,
    )

    model = Model(
        ModelConfig(audio_token_id=7, audio_config=WHISPER_ENCODER, text_config=TEXT)
    )
    inputs = dict(
        input_features=mx.random.normal((1, 32, 16)),
        audio_feature_lengths=mx.array([4]),
        audio_chunk_mapping=mx.array([0]),
    )
    return Case(model, inputs, 4, "model.whisper_encoder.")


def voxtral():
    from mlx_audio.stt.models.voxtral.config import ModelConfig
    from mlx_audio.stt.models.voxtral.voxtral import Model

    audio = dict(WHISPER_ENCODER, **TEXT)
    audio.update(intermediate_size=64)
    del audio["vocab_size"]
    model = Model(ModelConfig(audio_token_id=7, audio_config=audio, text_config=TEXT))
    features = mx.random.normal((1, 128, 16))
    count = model.get_audio_embeds(features).shape[0]
    return Case(model, dict(input_features=features), count, "audio_tower.")


def vibevoice_asr():
    from mlx_audio.stt.models.vibevoice_asr.config import ModelConfig
    from mlx_audio.stt.models.vibevoice_asr.vibevoice_asr import Model

    tokenizer = dict(
        vae_dim=4, encoder_n_filters=4, encoder_ratios=[2, 2], encoder_depths="1-1-1"
    )
    decoder = dict(TEXT, layer_types=["full_attention"])
    del decoder["head_dim"]
    model = Model(
        ModelConfig.from_dict(
            dict(
                acoustic_tokenizer_config=tokenizer,
                semantic_tokenizer_config=tokenizer,
                acoustic_vae_dim=4,
                semantic_vae_dim=4,
                decoder_config=decoder,
            )
        )
    )
    model._speech_pad_id = 7
    speech = mx.random.normal((1, 64))
    count = model.encode_speech(speech).shape[1]
    return Case(model, dict(input_features=speech), count, "acoustic_tokenizer.")


def moonshine():
    from mlx_audio.stt.models.moonshine.config import ModelConfig
    from mlx_audio.stt.models.moonshine.moonshine import Model

    model = Model(
        ModelConfig(
            vocab_size=VOCAB,
            hidden_size=16,
            intermediate_size=32,
            encoder_num_hidden_layers=1,
            decoder_num_hidden_layers=1,
            encoder_num_attention_heads=2,
            decoder_num_attention_heads=2,
        )
    )
    return Case(model, dict(input_features=mx.random.normal((4000,))))


def fireredasr2():
    from mlx_audio.stt.models.fireredasr2.config import ModelConfig
    from mlx_audio.stt.models.fireredasr2.fireredasr2 import FireRedASR2

    model = FireRedASR2(
        ModelConfig.from_dict(
            dict(
                idim=16,
                odim=VOCAB,
                d_model=16,
                encoder=dict(n_layers=1, n_head=2, d_model=16, kernel_size=3),
                decoder=dict(n_layers=1, n_head=2, d_model=16),
            )
        )
    )
    return Case(model, dict(input_features=mx.random.normal((1, 64, 16))))


def mms():
    from mlx_audio.stt.models.mms.mms import Model
    from mlx_audio.stt.models.wav2vec.wav2vec import ModelConfig

    model = Model(
        ModelConfig(
            vocab_size=VOCAB,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            conv_dim=(8, 8),
            conv_stride=(2, 2),
            conv_kernel=(3, 3),
            num_conv_pos_embeddings=4,
            num_conv_pos_embedding_groups=2,
            num_feat_extract_layers=2,
        )
    )
    return Case(model, dict(input_features=mx.random.normal((1, 400))), 0, "wav2vec2.")


def granite_speech5_ctc():
    from mlx_audio.stt.models.granite_speech5_ctc.config import ModelConfig
    from mlx_audio.stt.models.granite_speech5_ctc.granite_speech5 import Model

    encoder = dict(TEXT, num_hidden_layers=2, num_mel_bins=16, context_size=8)
    model = Model(
        ModelConfig(vocab_size=VOCAB, encoder_config=dict(encoder, conv_kernel_size=3))
    )
    # The encoder stacks four mel frames per input step.
    return Case(model, dict(input_features=mx.random.normal((1, 32, 64))))


def sensevoice():
    from mlx_audio.stt.models.sensevoice.config import ModelConfig
    from mlx_audio.stt.models.sensevoice.sensevoice import SenseVoiceSmall

    model = SenseVoiceSmall(
        ModelConfig(vocab_size=VOCAB, input_size=16, encoder_conf=SANM)
    )
    return Case(model, dict(input_features=mx.random.normal((1, 24, 16))))


def parakeet():
    from mlx_audio.stt.models.parakeet.audio import PreprocessArgs
    from mlx_audio.stt.models.parakeet.conformer import ConformerArgs
    from mlx_audio.stt.models.parakeet.ctc import ConvASRDecoderArgs
    from mlx_audio.stt.models.parakeet.parakeet import (
        CTCDecodingArgs,
        ParakeetCTC,
        ParakeetCTCArgs,
    )

    vocabulary = [f"piece{index}" for index in range(VOCAB - 1)]
    model = ParakeetCTC(
        ParakeetCTCArgs(
            preprocessor=PreprocessArgs(
                16000, "per_feature", 0.025, 0.01, "hann", 16, 512, 0.0
            ),
            encoder=ConformerArgs(
                feat_in=16,
                n_layers=1,
                d_model=16,
                n_heads=2,
                ff_expansion_factor=2,
                subsampling_factor=4,
                self_attention_model="rel_pos",
                subsampling="dw_striding",
                conv_kernel_size=3,
                subsampling_conv_channels=4,
                pos_emb_max_len=128,
            ),
            decoder=ConvASRDecoderArgs(
                feat_in=16, num_classes=-1, vocabulary=vocabulary
            ),
            decoding=CTCDecodingArgs(greedy=None),
        )
    )
    return Case(model, dict(input_features=mx.random.normal((1, 64, 16))))


CASES = {
    builder.__name__: builder
    for builder in (
        qwen3_asr,
        qwen2_audio,
        higgs_audio_3,
        whisper,
        canary,
        cohere_asr,
        glmasr,
        granite_speech,
        fun_asr_nano,
        moss_transcribe_diarize,
        voxtral,
        vibevoice_asr,
        moonshine,
        fireredasr2,
        mms,
        granite_speech5_ctc,
        sensevoice,
        parakeet,
    )
}


def test_every_family_has_a_random_model():
    assert set(CASES) == set(FAMILIES)


def test_qwen3_facade_can_be_prepared_before_trainer():
    from mlx_audio.stt.models.qwen3_asr.qwen3_asr import Model

    facade = Model(qwen3_asr().model.config)
    core = prepare_model_for_training(facade, verbose=False)
    assert core is facade._model
    assert Trainer(core, task="asr").model is core
    assert any(
        k.endswith("lora_b") for k, _ in tree_flatten(core.trainable_parameters())
    )


def test_fun_asr_raw_audio_uses_the_same_frames_as_inference():
    model = normalize_model(fun_asr_nano().model)
    model.eval()
    model._tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: [3], eos_token_id=2
    )
    audio = mx.random.normal((4000,))
    ids, embeddings = model._build_inputs_embeds(
        audio, language="English", hotwords=None, itn=True
    )
    example = ASRDataset([dict(audio=audio, text="hello")], model)[0]
    assert example["audio_positions"].size < example["input_features"].shape[1]
    assert mx.array_equal(example.pop("input_ids")[: ids.size], ids[0]).item()
    example.pop("completion_mask")
    actual = model.forward_logits(input_ids=ids, **example)
    assert mx.allclose(actual, model(ids, input_embeddings=embeddings)).item()


def test_vibevoice_extracts_ids_from_chat_template():
    model = normalize_model(vibevoice_asr().model)

    def chat_template(messages, *, tokenize, add_generation_prompt, return_dict=True):
        count = messages[0]["content"].count("<|box_start|>")
        ids = [1] + [7] * count + [4]
        return {"input_ids": ids} if return_dict else ids

    model.tokenizer = SimpleNamespace(
        apply_chat_template=chat_template,
        encode=lambda text, **kwargs: [3],
        eos_token_id=2,
    )
    example = model.prepare_example(mx.random.normal((64,)), "hello")
    assert example["input_ids"].tolist() == [1] + [7] * model.encode_speech(
        example["input_features"]
    ).shape[1] + [4, 3, 2]
    assert example["completion_mask"].sum() == 2


def test_qwen2_audio_rejects_truncated_speech():
    model = normalize_model(qwen2_audio().model)
    model._processor = SimpleNamespace(
        tokenizer=SimpleNamespace(
            apply_chat_template=lambda *args, **kwargs: "prompt",
            encode=lambda text, **kwargs: [3],
            eos_token_id=2,
        )
    )
    limit = model._mel_max_samples
    model.prepare_example(mx.zeros((limit,)), "hello")
    with pytest.raises(ValueError, match="Split Qwen2"):
        model.prepare_example(mx.zeros((limit + 1,)), "hello")


def test_parakeet_adapter_reload_preserves_validation_after_training(tmp_path):
    mx.random.seed(2)
    case = parakeet()
    data = [dict(**case.inputs, labels=[2, 3])]
    base = list(tree_flatten(case.model.parameters()))
    model = prepare_model_for_training(case.model, verbose=False)
    args = config(tmp_path, 2, batch_size=1)
    args.steps_per_eval = 1
    trainer = Trainer(
        model,
        args,
        task="asr",
        prepared=True,
        train_dataset=data,
        eval_dataset=data,
        optimizer=optim.Adam(learning_rate=1e-3),
    )
    loss = trainer.train()["val_loss"]
    restored = parakeet().model
    restored.load_weights(base)
    prepare_model_for_training(restored, checkpoint_path=tmp_path, verbose=False)
    reloaded = Trainer(restored, args, task="asr", prepared=True, eval_dataset=data)
    assert reloaded.evaluate()["val_loss"] == pytest.approx(loss, abs=1e-6)


@pytest.mark.parametrize(
    "build,targets",
    [
        (granite_speech, None),
        (fun_asr_nano, None),
        (qwen3_asr, None),
        (qwen3_asr, ["audio_tower.proj2"]),
    ],
)
def test_compile_matches_eager_adapter_updates(build, targets, tmp_path):
    def train(compiled):
        mx.random.seed(0)
        case = build()
        model = prepare_model_for_training(
            case.model, target_modules=targets, verbose=False
        )
        prompt = [1] + [7] * case.audio_count + [4]
        data = [sft_example(prompt, [3, 2], **case.inputs)]
        args = config(tmp_path, 2, batch_size=1)
        args.compile = compiled
        trainer = Trainer(
            model,
            args,
            task="asr",
            prepared=True,
            train_dataset=data,
            optimizer=optim.SGD(learning_rate=1e-3),
        )
        return trainer.train()["train_loss"], dict(
            tree_flatten(model.trainable_parameters())
        )

    loss, params = train(False)
    compiled_loss, compiled_params = train(True)
    assert compiled_loss == pytest.approx(loss, rel=1e-5)
    assert any(
        mx.any(v != 0).item()
        for k, v in compiled_params.items()
        if k.endswith("lora_b")
    )
    for key in params:
        assert mx.allclose(params[key], compiled_params[key], atol=1e-6).item(), key


@pytest.mark.parametrize("family", sorted(CASES))
def test_family_is_causal_reaches_the_encoder_and_trains_with_lora(family, tmp_path):
    pytest.importorskip("mlx_audio")
    mx.random.seed(0)
    case = CASES[family]()
    model = normalize_model(case.model)
    prompt = [1] + [7] * case.audio_count + [3, 4]
    tokens = {}
    if model.training_objective == "sft":
        tokens = {"input_ids": mx.array([prompt])}
        logits = model.forward_logits(**tokens, **case.inputs)
        assert logits.shape == (1, len(prompt), VOCAB)
        # Teacher forcing must not let a later token change earlier logits.
        changed = tokens["input_ids"].at[:, -1].add(1)
        again = model.forward_logits(input_ids=changed, **case.inputs)
        assert mx.allclose(logits[:, :-1], again[:, :-1], atol=1e-4).item()

    def total(m):
        return m.forward_logits(**tokens, **case.inputs).astype(mx.float32).sum()

    _, grads = nn.value_and_grad(model, total)(model)
    assert any(
        mx.abs(gradient).sum().item() > 0
        for name, gradient in tree_flatten(grads)
        if name.startswith(case.encoder_prefix)
    )

    if model.training_objective == "ctc":
        data = [{**case.inputs, "labels": labels} for labels in ([3, 4, 5], [5, 3])]
    else:
        data = [
            {**case.inputs, **sft_example(prompt, transcript)}
            for transcript in ([5, 6, 2], [6, 5, 5, 2])
        ]
    # Train through the CLI's default LoRA setup.
    model = prepare_model_for_training(model, train_type="lora")
    model.train()
    trainer = Trainer(
        model,
        config(tmp_path, 12),
        task="asr",
        train_dataset=data,
        eval_dataset=data,
        prepared=True,
        optimizer=optim.Adam(learning_rate=3e-3),
    )
    before = trainer.evaluate()["val_loss"]
    after = trainer.train()["val_loss"]
    assert math.isfinite(after) and after < before
