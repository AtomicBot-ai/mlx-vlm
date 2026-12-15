from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from ..minicpm_ocr.precision import preserve_norm_precision
from ..qwen3_5.language import Qwen3_5Model
from ..qwen3_5.qwen3_5 import NORM_WEIGHT_SUFFIXES, should_shift_norm_weights
from .audio import AudioAdaptor, AudioEncoder
from .decision import Question
from .processing import HOP_LENGTH, decode_audio


@dataclass
class DecisionOutput:
    choice_logits: mx.array
    noul_logits: mx.array
    score_logits: mx.array
    decision_state: mx.array


class DecisionHeads(nn.Module):
    def __init__(self, config):
        super().__init__()
        size = config.text_config.hidden_size
        self.choice = nn.Linear(size, config.max_choice_options)
        self.noul = nn.Linear(size, 1)
        self.score = nn.Linear(size, config.max_score_levels)

    def __call__(self, state):
        return DecisionOutput(
            self.choice(state), self.noul(state).squeeze(-1), self.score(state), state
        )


class Model(nn.Module):
    decision_types = ("choice", "bool", "noul", "score")
    decision_media = ("audio",)

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.language_model = Qwen3_5Model(config.text_config)
        preserve_norm_precision(self.language_model)
        self.audio_encoder = AudioEncoder(config.audio_config)
        self.audio_adaptor = AudioAdaptor(
            config.audio_config, config.text_config.hidden_size
        )
        self.jev_decision_head = DecisionHeads(config)

    def sanitize(self, weights):
        # Only the Qwen3.5 decoder uses zero-centered norm scales. Its causal
        # convolution distinguishes source weights from already converted MLX weights.
        shift = should_shift_norm_weights(weights)
        result = {}
        for key, value in weights.items():
            if key.startswith("audio_encoder.conv") and ".conv." in key:
                key = key.replace(".conv.", ".")
                if key.endswith(".weight"):
                    value = value.swapaxes(1, 2)
            elif shift and key.startswith("language_model."):
                if key.endswith("conv1d.weight"):
                    value = value.swapaxes(1, 2)
                elif key.endswith(NORM_WEIGHT_SUFFIXES):
                    value = value.astype(mx.float32) + 1
                elif key.endswith("linear_attn.norm.weight"):
                    value = value.astype(mx.float32)
            result[key] = value
        return result

    @staticmethod
    def cast_predicate(path):
        return not (
            path.startswith("language_model.")
            and path.endswith(
                (*NORM_WEIGHT_SUFFIXES, "linear_attn.norm.weight", "A_log")
            )
        )

    @staticmethod
    def quant_predicate(path, module):
        # Quantizing the acoustic projections changes instrument classifications.
        return path.startswith("language_model.")

    def audio_token_count(self, frames):
        config = self.config.audio_config
        window = config.window_size
        rate = 4 * config.adaptor_downsample_rate
        whole, tail = divmod(frames, window)
        return whole * ((window + rate - 1) // rate) + (tail + rate - 1) // rate

    def encode_audio(self, speech):
        config = self.config.audio_config
        if not speech or any(
            x.ndim != 2 or not x.shape[0] or x.shape[1] != config.input_size
            for x in speech
        ):
            raise ValueError(
                "Expected one or more nonempty [frames, mel bins] features"
            )
        # Preserve upstream window boundaries and padding groups. Padding before
        # the second biased convolution can affect the final valid frame.
        windows = [
            (i, j, x[j : j + config.window_size])
            for i, x in enumerate(speech)
            for j in range(0, x.shape[0], config.window_size)
        ]
        windows.sort(key=lambda item: item[2].shape[0])
        groups = []
        for item in windows:
            if (
                not groups
                or len(groups[-1]) == config.max_windows_per_batch
                or item[2].shape[0] > groups[-1][-1][2].shape[0] + config.bin_threshold
            ):
                groups.append([])
            groups[-1].append(item)
        encoded = [[] for _ in speech]
        for group in groups:
            lengths = [x.shape[0] for _, _, x in group]
            batch = mx.stack(
                [
                    mx.pad(x, ((0, lengths[-1] - x.shape[0]), (0, 0)))
                    for _, _, x in group
                ]
            )
            features = self.audio_adaptor(self.audio_encoder(batch, mx.array(lengths)))
            for (i, start, _), length, x in zip(group, lengths, features):
                encoded[i].append((start, x[: self.audio_token_count(length)]))
        return [
            mx.concatenate([x for _, x in sorted(parts, key=lambda p: p[0])])
            for parts in encoded
        ]

    def _decide(self, input_ids, acoustic, starts, positions, cache=None, offset=0):
        embeds = self.language_model.embed_tokens(mx.maximum(input_ids, 0))
        embeds = mx.where((input_ids == -60)[..., None], 0, embeds)
        indices = [
            i
            for begin, x in zip(starts, acoustic)
            for i in range(begin, begin + x.shape[0])
        ]
        embeds[0, mx.array(indices)] = mx.concatenate(acoustic)
        sequence = mx.arange(offset, offset + input_ids.shape[1])
        position_ids = mx.broadcast_to(sequence, (3, 1, sequence.size))
        hidden = self.language_model(
            input_ids, inputs_embeds=embeds, position_ids=position_ids, cache=cache
        )
        return self.jev_decision_head(hidden[:, positions])

    def __call__(
        self,
        input_ids,
        speech,
        feature_beg,
        fake_token_len,
        decision_position=None,
        decision_positions=None,
    ):
        if (
            input_ids.ndim != 2
            or input_ids.shape[0] != 1
            or (decision_position is None) == (decision_positions is None)
        ):
            raise ValueError(
                "Expected one input sequence and one set of decision positions"
            )
        positions = (
            [int(decision_position)]
            if decision_positions is None
            else [int(position) for position in decision_positions]
        )
        if (
            not positions
            or positions != sorted(set(positions))
            or not 0 <= positions[0] <= positions[-1] < input_ids.shape[1]
        ):
            raise ValueError(
                "Decision positions must be increasing and inside the input"
            )
        feature_beg = [int(start) for start in feature_beg]
        fake_token_len = [int(count) for count in fake_token_len]
        acoustic = self.encode_audio(speech)
        if len(acoustic) != len(feature_beg) or fake_token_len != [
            x.shape[0] for x in acoustic
        ]:
            raise ValueError("Audio span lengths must match the encoded audio")
        end = 0
        for start, count in zip(feature_beg, fake_token_len):
            if start < end or start + count > input_ids.shape[1]:
                raise ValueError("Audio spans must be ordered and inside the input")
            end = start + count
        return self._decide(
            input_ids,
            acoustic,
            feature_beg,
            positions if decision_positions is not None else positions[0],
        )

    def predict(
        self,
        processor,
        state,
        questions,
        *,
        audio=None,
        audio_roles=None,
        streaming=False,
        pad_final_chunk=False,
    ):
        if not isinstance(streaming, bool) or not isinstance(pad_final_chunk, bool):
            raise ValueError("streaming and pad_final_chunk must be booleans")
        if state is not None or audio is None:
            raise ValueError("Jev expects audio attachments and state=None")
        clips = list(audio) if isinstance(audio, (list, tuple)) else [audio]
        if not 1 <= len(clips) <= 2:
            raise ValueError("Jev accepts one or two audio attachments")
        roles = ["input"] * len(clips) if audio_roles is None else audio_roles
        if len(roles) != len(clips) or any(
            r not in ("input", "reference", "comparison") for r in roles
        ):
            raise ValueError("Give each clip an input, reference or comparison role")
        if streaming:
            from .streaming import predict_stream

            if len(questions) != 1 or len(clips) != 1:
                raise ValueError(
                    "Streaming Jev accepts one audio stream and one question"
                )
            name, question = next(iter(questions.items()))
            wave = decode_audio(clips[0], streaming=True)
            return predict_stream(
                self, processor, name, question, roles[0], wave, pad_final_chunk
            )
        if pad_final_chunk:
            raise ValueError("pad_final_chunk requires streaming=True")
        waves = [decode_audio(clip) for clip in clips]
        counts = [self.audio_token_count(len(w) // HOP_LENGTH) for w in waves]
        prepared = {}
        for name, spec in questions.items():
            q = Question.prepare(name, spec, self.config)
            ids, starts = processor.pack(
                processor.prefix(name, q.prompt(), roles), counts
            )
            prepared[name] = (q, ids, starts)
        acoustic = self.encode_audio([processor.log_mel(w) for w in waves])
        answers, tokens = {}, 0
        for name, (q, ids, starts) in prepared.items():
            output = self._decide(ids, acoustic, starts, -1)
            answers[name] = q.answer(q.probabilities(output)[0].tolist())
            tokens += ids.shape[1]
        return {
            "model": self.config.release_model_name,
            "answers": answers,
            "usage": {"input_tokens": tokens, "output_tokens": 0},
        }
